// Sheaf-ADMM GPU kernels (gfx1102 / RDNA3, wave32).
//
// Compiled by build.rs with `hipcc --genco` into a standalone code object that
// `backend/sheaf_hip.rs` loads at runtime with hipModuleLoadData. Deliberately
// NOT linked through the static hipcc archive: that path drops some kernels'
// fatbin registration (the adamw.hip bug), and runtime module loading
// sidesteps registration entirely.
//
// Three groups:
//  1. generic graph ops the Sheaf tape needs (gather rows, scatter-add rows,
//     batched mat-vec) with their backward;
//  2. the fused ADMM core (one workgroup per maze): K sweeps of x-prox → CG
//     z-solve over the LoRA sheaf Laplacian → dual update, forward and
//     hand-differentiated reverse (mirrors modgrad-sheaf/src/fused.rs);
//  3. small dense helpers for the encoder/decoder (norms, activations, CE,
//     column sums) — the GEMMs themselves go through hipBLAS.

#include <hip/hip_runtime.h>

#define DV 10
#define DE 5
#define LR 4
#define ND 8
#define LA (ND * DE * LR) // 160: LoRA A block per agent
#define LB (ND * DV * LR) // 320: LoRA B block per agent
#define RMN (ND * DE * DV) // 400: restriction maps
#define MAXC 8            // max CG iterations supported
#define NT 288            // threads per workgroup for the fused core (≥ 272 edges: one edge pass)

// ─────────────────────────── 1. generic graph ops ───────────────────────────

// out[k, :] = x[idx[k], :]
extern "C" __global__ void gather_rows_f32(const float* x, const unsigned* idx, float* out, int e, int d) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= e * d) return;
    int k = t / d, i = t % d;
    out[t] = x[(size_t)idx[k] * d + i];
}

// out[idx[k], :] += src[k, :]   (float atomics: order-nondeterministic)
extern "C" __global__ void scatter_add_rows_f32(const float* src, const unsigned* idx, float* out, int e, int d) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= e * d) return;
    int k = t / d, i = t % d;
    atomicAdd(&out[(size_t)idx[k] * d + i], src[t]);
}

// out[b, i] = sum_j x[b, j] * w[b, i, j]
extern "C" __global__ void bmv_f32(const float* x, const float* w, float* out, int e, int m, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= e * m) return;
    int b = t / m, i = t % m;
    const float* xb = x + (size_t)b * k;
    const float* wr = w + ((size_t)b * m + i) * k;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += xb[j] * wr[j];
    out[t] = s;
}

// dx[b, j] += sum_i g[b, i] * w[b, i, j]
extern "C" __global__ void bmv_bwd_dx_f32(const float* g, const float* w, float* dx, int e, int m, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= e * k) return;
    int b = t / k, j = t % k;
    const float* gb = g + (size_t)b * m;
    const float* wb = w + (size_t)b * m * k;
    float s = 0.f;
    for (int i = 0; i < m; ++i) s += gb[i] * wb[i * k + j];
    dx[t] += s;
}

// dw[b, i, j] += g[b, i] * x[b, j]
extern "C" __global__ void bmv_bwd_dw_f32(const float* g, const float* x, float* dw, int e, int m, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= e * m * k) return;
    int b = t / (m * k), r = t % (m * k), i = r / k, j = r % k;
    dw[t] += g[(size_t)b * m + i] * x[(size_t)b * k + j];
}

// ─────────────────────────── 2. fused ADMM core ─────────────────────────────

struct CoreArgs {
    const float* h;
    const float* qd;
    const float* q;
    const float* l1;
    const float* up;
    const float* la;
    const float* lb;
    const float* rm;
    const unsigned* eu;
    const unsigned* ev;
    const unsigned* esu;
    const unsigned* esv;
    const unsigned* inc_ptr;
    const unsigned* inc;
    float* zs;   // [B, K+1, NV]
    float* ys;   // [B, K+1, NV]
    float* xw;   // [B, W, NV]
    const float* gxw; // [B, W, NV]
    float* g_h;
    float* g_qd;
    float* g_q;
    float* g_l1;
    float* g_up;
    float* g_la;
    float* g_lb;
    float* g_rm; // [B, RMN] per-maze partials
    float* g_rho; // [B] per-maze d loss / d rho partials
    float* hist; // [B, (3C+1), NV]
    int n_agents;
    int n_edges;
    int k_iters;
    int window;
    int cg_iters;
    float rho;
    float gamma;
    float scale;
    float eps;
};

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_down(v, o);
    int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        int nw = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 0; i < nw; ++i) s += red[i];
        red[32] = s;
    }
    __syncthreads();
    float r = red[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_dot(const float* a, const float* b, int n, float* red) {
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += a[i] * b[i];
    return block_sum(s, red);
}

// (R + s A Bᵀ) z → out[DE], btz[LR]
__device__ __forceinline__ void ep_apply(const float* R, const float* A, const float* B, const float* z, float s,
                                         float* out, float* btz) {
#pragma unroll
    for (int rr = 0; rr < LR; ++rr) {
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < DV; ++j) a += B[j * LR + rr] * z[j];
        btz[rr] = a;
    }
#pragma unroll
    for (int i = 0; i < DE; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < DV; ++j) acc += R[i * DV + j] * z[j];
        float lo = 0.f;
#pragma unroll
        for (int rr = 0; rr < LR; ++rr) lo += A[i * LR + rr] * btz[rr];
        out[i] = acc + s * lo;
    }
}

// (R + s A Bᵀ)ᵀ g → out[DV], atg[LR]
__device__ __forceinline__ void ep_adjoint(const float* R, const float* A, const float* B, const float* g, float s,
                                           float* out, float* atg) {
#pragma unroll
    for (int rr = 0; rr < LR; ++rr) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < DE; ++i) a += A[i * LR + rr] * g[i];
        atg[rr] = a;
    }
#pragma unroll
    for (int j = 0; j < DV; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < DE; ++i) acc += R[i * DV + j] * g[i];
        float lo = 0.f;
#pragma unroll
        for (int rr = 0; rr < LR; ++rr) lo += B[j * LR + rr] * atg[rr];
        out[j] = acc + s * lo;
    }
}

// out = a·Σ_inc ±c + b·w   (deterministic per-agent incidence gather)
__device__ __forceinline__ void gather_inc(const CoreArgs& A, const float* c, const float* w, float* out, float a, float b,
                                           bool accumulate) {
    int nv = A.n_agents * DV;
    for (int idx = threadIdx.x; idx < nv; idx += blockDim.x) {
        int n = idx / DV, j = idx % DV;
        float acc = 0.f;
        for (unsigned k = A.inc_ptr[n]; k < A.inc_ptr[n + 1]; ++k) {
            unsigned ent = A.inc[k];
            unsigned e = ent >> 1, ep = ent & 1u;
            float v = c[(e * 2 + ep) * DV + j];
            acc += ep ? -v : v;
        }
        float r = a * acc + b * w[idx];
        out[idx] = accumulate ? out[idx] + r : r;
    }
}

// out = γ L w + ρ w
__device__ void core_matvec(const CoreArgs& A, const float* s_rm, const float* la, const float* lb, const float* w,
                            float* out, float* c) {
    for (int e = threadIdx.x; e < A.n_edges; e += blockDim.x) {
        unsigned u = A.eu[e], v = A.ev[e], su = A.esu[e], sv = A.esv[e];
        const float* Ru = s_rm + su * DE * DV;
        const float* Rv = s_rm + sv * DE * DV;
        const float* Au = la + (size_t)u * LA + su * DE * LR;
        const float* Av = la + (size_t)v * LA + sv * DE * LR;
        const float* Bu = lb + (size_t)u * LB + su * DV * LR;
        const float* Bv = lb + (size_t)v * LB + sv * DV * LR;
        float zu[DV], zv[DV], fu[DE], fv[DE], res[DE], tmp[LR];
#pragma unroll
        for (int j = 0; j < DV; ++j) { zu[j] = w[u * DV + j]; zv[j] = w[v * DV + j]; }
        ep_apply(Ru, Au, Bu, zu, A.scale, fu, tmp);
        ep_apply(Rv, Av, Bv, zv, A.scale, fv, tmp);
#pragma unroll
        for (int i = 0; i < DE; ++i) res[i] = fu[i] - fv[i];
        ep_adjoint(Ru, Au, Bu, res, A.scale, c + (e * 2) * DV, tmp);
        ep_adjoint(Rv, Av, Bv, res, A.scale, c + (e * 2 + 1) * DV, tmp);
    }
    __syncthreads();
    gather_inc(A, c, w, out, A.gamma, A.rho, false);
    __syncthreads();
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

// gR += a1 ⊗ b1 + sign2 · a2 ⊗ b2  (a: [DE], b: [DV]).
// Restriction-map grads are shared by every edge of a direction, so naive
// per-lane LDS atomics serialize 32-way on the same address. Edges are sorted
// by direction slot (FusedTopo::build), so most waves are direction-uniform:
// reduce across the wave with shuffles and issue ONE atomic per entry.
__device__ __forceinline__ void acc_rgrad(float* gR, const float* a1, const float* b1, const float* a2, const float* b2,
                                          float sign2, bool uniform, bool lead, bool valid) {
#pragma unroll
    for (int i = 0; i < DE; ++i) {
#pragma unroll
        for (int j = 0; j < DV; ++j) {
            float v = valid ? (a1[i] * b1[j] + sign2 * a2[i] * b2[j]) : 0.f;
            if (uniform) {
                v = wave_sum(v);
                if (lead) atomicAdd(&gR[i * DV + j], v);
            } else if (valid) {
                atomicAdd(&gR[i * DV + j], v);
            }
        }
    }
}

// Reverse of core_matvec at input w with output cotangent gsign·g:
// gw += ρ·gsign·g + (∂Lw/∂w)ᵀ(γ·gsign·g); LoRA grads into gla/glb (one writer
// per (agent, slot) — no atomics); restriction-map grads into s_grm (LDS
// atomics, wave-reduced when the wave's edges share a direction); this thread's
// share of d/dρ = gsign·⟨g, w⟩ into the register accumulator grho.
__device__ void core_matvec_bwd(const CoreArgs& A, const float* s_rm, const float* la, const float* lb, const float* w,
                                const float* g, float gsign, float* gw, float* gla, float* glb, float* s_grm, float* c,
                                float& grho) {
    const float s = A.scale;
    {
        const int nv = A.n_agents * DV;
        float part = 0.f;
        for (int idx = threadIdx.x; idx < nv; idx += blockDim.x) part += g[idx] * w[idx];
        grho += gsign * part;
    }
    const int lane = threadIdx.x % warpSize;
    // uniform trip count across the block: every lane reaches the shuffles
    for (int base = 0; base < A.n_edges; base += blockDim.x) {
        const int e_raw = base + threadIdx.x;
        const bool valid = e_raw < A.n_edges;
        const int e = valid ? e_raw : A.n_edges - 1;
        unsigned u = A.eu[e], v = A.ev[e], su = A.esu[e], sv = A.esv[e];
        const unsigned key = su * ND + sv;
        const bool uniform = __all(!valid || key == (unsigned)__shfl((int)key, 0));
        const bool lead = lane == 0;
        const float* Ru = s_rm + su * DE * DV;
        const float* Rv = s_rm + sv * DE * DV;
        const float* Au = la + (size_t)u * LA + su * DE * LR;
        const float* Av = la + (size_t)v * LA + sv * DE * LR;
        const float* Bu = lb + (size_t)u * LB + su * DV * LR;
        const float* Bv = lb + (size_t)v * LB + sv * DV * LR;
        float* gAu = gla + (size_t)u * LA + su * DE * LR;
        float* gAv = gla + (size_t)v * LA + sv * DE * LR;
        float* gBu = glb + (size_t)u * LB + su * DV * LR;
        float* gBv = glb + (size_t)v * LB + sv * DV * LR;
        float* gRu = s_grm + su * DE * DV;
        float* gRv = s_grm + sv * DE * DV;

        float zu[DV], zv[DV], fu[DE], fv[DE], res[DE];
        float btz_u[LR], btz_v[LR], atr_u[LR], atr_v[LR], btg[LR], atg[LR];
        float gcu[DV], gcv[DV], gres[DE], tmp[DE];
#pragma unroll
        for (int j = 0; j < DV; ++j) {
            zu[j] = w[u * DV + j];
            zv[j] = w[v * DV + j];
            gcu[j] = A.gamma * gsign * g[u * DV + j];
            gcv[j] = -A.gamma * gsign * g[v * DV + j];
        }
        ep_apply(Ru, Au, Bu, zu, s, fu, btz_u);
        ep_apply(Rv, Av, Bv, zv, s, fv, btz_v);
#pragma unroll
        for (int i = 0; i < DE; ++i) res[i] = fu[i] - fv[i];
#pragma unroll
        for (int rr = 0; rr < LR; ++rr) {
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int i = 0; i < DE; ++i) { a += Au[i * LR + rr] * res[i]; b += Av[i * LR + rr] * res[i]; }
            atr_u[rr] = a;
            atr_v[rr] = b;
        }
        // cu = Rᵀres + s·B(Aᵀres) backward (u endpoint): gres = R gcu + s·A(Bᵀgcu)
        ep_apply(Ru, Au, Bu, gcu, s, gres, btg);
        if (valid) {
#pragma unroll
            for (int i = 0; i < DE; ++i)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gAu[i * LR + rr] += s * res[i] * btg[rr];
#pragma unroll
            for (int j = 0; j < DV; ++j)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gBu[j * LR + rr] += s * gcu[j] * atr_u[rr];
        }
        // cv backward (v endpoint)
        ep_apply(Rv, Av, Bv, gcv, s, tmp, btg);
#pragma unroll
        for (int i = 0; i < DE; ++i) gres[i] += tmp[i];
        if (valid) {
#pragma unroll
            for (int i = 0; i < DE; ++i)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gAv[i * LR + rr] += s * res[i] * btg[rr];
#pragma unroll
            for (int j = 0; j < DV; ++j)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gBv[j * LR + rr] += s * gcv[j] * atr_v[rr];
        }
        // fz_u = R z_u + s·A(Bᵀz_u), cotangent +gres
        float cu[DV];
        ep_adjoint(Ru, Au, Bu, gres, s, cu, atg);
        if (valid) {
#pragma unroll
            for (int j = 0; j < DV; ++j) c[(e * 2) * DV + j] = cu[j];
#pragma unroll
            for (int i = 0; i < DE; ++i)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gAu[i * LR + rr] += s * gres[i] * btz_u[rr];
#pragma unroll
            for (int j = 0; j < DV; ++j)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gBu[j * LR + rr] += s * zu[j] * atg[rr];
        }
        // fz_v, cotangent −gres (sign applied in the gather and the grads)
        float cv[DV];
        ep_adjoint(Rv, Av, Bv, gres, s, cv, atg);
        if (valid) {
#pragma unroll
            for (int j = 0; j < DV; ++j) c[(e * 2 + 1) * DV + j] = cv[j];
#pragma unroll
            for (int i = 0; i < DE; ++i)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gAv[i * LR + rr] -= s * gres[i] * btz_v[rr];
#pragma unroll
            for (int j = 0; j < DV; ++j)
#pragma unroll
                for (int rr = 0; rr < LR; ++rr) gBv[j * LR + rr] -= s * zv[j] * atg[rr];
        }
        // restriction-map grads: gR[su] += res⊗gcu + gres⊗zu ; gR[sv] += res⊗gcv − gres⊗zv
        acc_rgrad(gRu, res, gcu, gres, zu, 1.0f, uniform, lead, valid);
        acc_rgrad(gRv, res, gcv, gres, zv, -1.0f, uniform, lead, valid);
    }
    __syncthreads();
    gather_inc(A, c, g, gw, 1.0f, A.rho * gsign, true);
    __syncthreads();
}

__device__ __forceinline__ void x_update_el(const CoreArgs& A, int mo, int i, float z, float y, float* x) {
    float num = A.rho * (z - y) - A.q[mo + i];
    float inv = 1.0f / (A.qd[mo + i] + A.rho);
    float tt = num * inv;
    float thr = A.l1[mo + i] * inv;
    float st = fmaxf(tt - thr, 0.f) - fmaxf(-tt - thr, 0.f);
    x[i] = fminf(fmaxf(st, 0.f), A.up[mo + i]);
}

// Shared-memory layout (floats): rm[RMN] | grm[RMN] | red[64] | scal[4*(MAXC+1)] | vec*NV ... | c[E*2*DV]
extern "C" __global__ void __launch_bounds__(NT) sheaf_core_fwd(CoreArgs A) {
    extern __shared__ float sm[];
    const int m = blockIdx.x;
    const int nv = A.n_agents * DV;
    const int mo = m * nv;
    const float* la = A.la + (size_t)m * A.n_agents * LA;
    const float* lb = A.lb + (size_t)m * A.n_agents * LB;
    float* s_rm = sm;
    float* red = s_rm + 2 * RMN;
    float* z = red + 64 + 4 * (MAXC + 1);
    float* y = z + nv;
    float* x = y + nv;
    float* zt = x + nv;
    float* X = zt + nv;
    float* r = X + nv;
    float* p = r + nv;
    float* ap = p + nv;
    float* c = ap + nv;
    for (int i = threadIdx.x; i < RMN; i += blockDim.x) s_rm[i] = A.rm[i];
    float* zs = A.zs + (size_t)m * (A.k_iters + 1) * nv;
    float* ys = A.ys + (size_t)m * (A.k_iters + 1) * nv;
    float* xw = A.xw + (size_t)m * A.window * nv;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        z[i] = A.h[mo + i];
        y[i] = 0.f;
        zs[i] = z[i];
        ys[i] = 0.f;
    }
    __syncthreads();
    for (int k = 0; k < A.k_iters; ++k) {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            x_update_el(A, mo, i, z[i], y[i], x);
            zt[i] = x[i] + y[i];
            X[i] = zt[i];
        }
        __syncthreads();
        core_matvec(A, s_rm, la, lb, X, ap, c);
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            r[i] = A.rho * zt[i] - ap[i];
            p[i] = r[i];
        }
        __syncthreads();
        float rtr = block_dot(r, r, nv, red);
        for (int it = 0; it < A.cg_iters; ++it) {
            core_matvec(A, s_rm, la, lb, p, ap, c);
            float ptap = block_dot(p, ap, nv, red);
            float alpha = rtr * (1.0f / (ptap + A.eps));
            for (int i = threadIdx.x; i < nv; i += blockDim.x) {
                X[i] += p[i] * alpha;
                r[i] -= ap[i] * alpha;
            }
            __syncthreads();
            float rtr_new = block_dot(r, r, nv, red);
            float beta = rtr_new * (1.0f / (rtr + A.eps));
            for (int i = threadIdx.x; i < nv; i += blockDim.x) p[i] = r[i] + p[i] * beta;
            __syncthreads();
            rtr = rtr_new;
        }
        const bool in_win = k >= A.k_iters - A.window;
        const int w = k - (A.k_iters - A.window);
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            y[i] += x[i] - X[i];
            z[i] = X[i];
            zs[(size_t)(k + 1) * nv + i] = z[i];
            ys[(size_t)(k + 1) * nv + i] = y[i];
            if (in_win) xw[(size_t)w * nv + i] = x[i];
        }
        __syncthreads();
    }
}

// Reverse sweep loop. Expects g_la/g_lb/g_qd/g_q/g_l1/g_up zeroed by the host.
extern "C" __global__ void __launch_bounds__(NT) sheaf_core_bwd(CoreArgs A) {
    extern __shared__ float sm[];
    const int m = blockIdx.x;
    const int nv = A.n_agents * DV;
    const int mo = m * nv;
    const int C = A.cg_iters;
    const float* la = A.la + (size_t)m * A.n_agents * LA;
    const float* lb = A.lb + (size_t)m * A.n_agents * LB;
    float* gla = A.g_la + (size_t)m * A.n_agents * LA;
    float* glb = A.g_lb + (size_t)m * A.n_agents * LB;
    float* s_rm = sm;
    float* s_grm = s_rm + RMN;
    float* red = s_grm + RMN;
    float* scal = red + 64; // rtr[C+1] | ptap[C] | alpha[C] | beta[C]
    float* s_rtr = scal;
    float* s_ptap = s_rtr + (MAXC + 1);
    float* s_alpha = s_ptap + (MAXC + 1);
    float* s_beta = s_alpha + (MAXC + 1);
    float* x = scal + 4 * (MAXC + 1);
    float* zt = x + nv;
    float* gz = zt + nv;
    float* gy = gz + nv;
    float* gx = gy + nv;
    float* gzo = gx + nv;
    float* gp = gzo + nv;
    float* gr = gp + nv;
    float* gpi = gr + nv;
    float* gap = gpi + nv;
    float* c = gap + nv;
    for (int i = threadIdx.x; i < RMN; i += blockDim.x) {
        s_rm[i] = A.rm[i];
        s_grm[i] = 0.f;
    }
    const float* zs = A.zs + (size_t)m * (A.k_iters + 1) * nv;
    const float* ys = A.ys + (size_t)m * (A.k_iters + 1) * nv;
    const float* gxw = A.gxw + (size_t)m * A.window * nv;
    float* hr = A.hist + (size_t)m * (3 * C + 1) * nv; // r_0..r_C
    float* hp = hr + (size_t)(C + 1) * nv;             // p_0..p_{C-1}
    float* hap = hp + (size_t)C * nv;                  // Ap_0..Ap_{C-1}
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        gz[i] = 0.f;
        gy[i] = 0.f;
    }
    float grho = 0.f; // this thread's share of d loss / d rho (block-summed at the end)
    __syncthreads();
    for (int k = A.k_iters - 1; k >= 0; --k) {
        const float* z = zs + (size_t)k * nv;
        const float* y = ys + (size_t)k * nv;
        // ── recompute the sweep forward, recording the CG history ──
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            x_update_el(A, mo, i, z[i], y[i], x);
            zt[i] = x[i] + y[i];
        }
        __syncthreads();
        float* R_ = gpi; // temporaries until the reverse starts
        float* P_ = gr;
        float* AP_ = gap;
        core_matvec(A, s_rm, la, lb, zt, AP_, c);
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            R_[i] = A.rho * zt[i] - AP_[i];
            P_[i] = R_[i];
            hr[i] = R_[i];
        }
        __syncthreads();
        float rtr = block_dot(R_, R_, nv, red);
        if (threadIdx.x == 0) s_rtr[0] = rtr;
        for (int it = 0; it < C; ++it) {
            core_matvec(A, s_rm, la, lb, P_, AP_, c);
            float ptap = block_dot(P_, AP_, nv, red);
            float alpha = rtr * (1.0f / (ptap + A.eps));
            for (int i = threadIdx.x; i < nv; i += blockDim.x) {
                hp[(size_t)it * nv + i] = P_[i];
                hap[(size_t)it * nv + i] = AP_[i];
                R_[i] -= AP_[i] * alpha;
            }
            __syncthreads();
            float rtr_new = block_dot(R_, R_, nv, red);
            float beta = rtr_new * (1.0f / (rtr + A.eps));
            for (int i = threadIdx.x; i < nv; i += blockDim.x) {
                hr[(size_t)(it + 1) * nv + i] = R_[i];
                P_[i] = R_[i] + P_[i] * beta;
            }
            if (threadIdx.x == 0) {
                s_ptap[it] = ptap;
                s_alpha[it] = alpha;
                s_beta[it] = beta;
                s_rtr[it + 1] = rtr_new;
            }
            __syncthreads();
            rtr = rtr_new;
        }
        // ── reverse: y' = y + x − z' ──
        const bool in_win = k >= A.k_iters - A.window;
        const int w = k - (A.k_iters - A.window);
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            gx[i] = (in_win ? gxw[(size_t)w * nv + i] : 0.f) + gy[i];
            gzo[i] = gz[i] - gy[i];
            gp[i] = 0.f;
            gr[i] = 0.f;
        }
        __syncthreads();
        float grtr_next = 0.f;
        for (int i = C - 1; i >= 0; --i) {
            const float* pi = hp + (size_t)i * nv;
            const float* api = hap + (size_t)i * nv;
            const float* r1 = hr + (size_t)(i + 1) * nv;
            const float rtr_i = s_rtr[i], rtr_1 = s_rtr[i + 1];
            const float alpha = s_alpha[i], beta = s_beta[i], ptap = s_ptap[i];
            float part = 0.f;
            for (int t = threadIdx.x; t < nv; t += blockDim.x) {
                gr[t] += gp[t];
                part += gp[t] * pi[t];
                gpi[t] = gp[t] * beta;
            }
            float gbeta = block_sum(part, red);
            float inv_b = 1.0f / (rtr_i + A.eps);
            grtr_next += gbeta * inv_b;
            float grtr_i = gbeta * rtr_1 * (-inv_b * inv_b);
            part = 0.f;
            for (int t = threadIdx.x; t < nv; t += blockDim.x) {
                gr[t] += 2.0f * grtr_next * r1[t];
                part += gzo[t] * pi[t] - gr[t] * api[t];
                gap[t] = -gr[t] * alpha;
                gpi[t] += gzo[t] * alpha;
            }
            float galpha = block_sum(part, red);
            float inv_a = 1.0f / (ptap + A.eps);
            grtr_i += galpha * inv_a;
            float gptap = galpha * rtr_i * (-inv_a * inv_a);
            for (int t = threadIdx.x; t < nv; t += blockDim.x) {
                gpi[t] += gptap * api[t];
                gap[t] += gptap * pi[t];
            }
            __syncthreads();
            core_matvec_bwd(A, s_rm, la, lb, pi, gap, 1.0f, gpi, gla, glb, s_grm, c, grho);
            float* tswap = gp;
            gp = gpi;
            gpi = tswap;
            grtr_next = grtr_i;
        }
        // p_0 = r_0, rtr_0 = r_0·r_0, r_0 = ρ zt − A zt, X_0 = zt
        for (int t = threadIdx.x; t < nv; t += blockDim.x) {
            gr[t] += gp[t] + 2.0f * grtr_next * hr[t];
            gzo[t] = gzo[t] + A.rho * gr[t]; // gzt accumulates into gzo
            grho += gr[t] * zt[t];           // explicit ρ·zt term of r_0
        }
        __syncthreads();
        core_matvec_bwd(A, s_rm, la, lb, zt, gr, -1.0f, gzo, gla, glb, s_grm, c, grho);
        // zt = x + y ; x = prox(z, y)
        for (int t = threadIdx.x; t < nv; t += blockDim.x) {
            float gxt = gx[t] + gzo[t];
            float gyt = gy[t] + gzo[t];
            float num = A.rho * (z[t] - y[t]) - A.q[mo + t];
            float inv = 1.0f / (A.qd[mo + t] + A.rho);
            float tt = num * inv;
            float thr = A.l1[mo + t] * inv;
            float tm = tt - thr, ntm = -tt - thr;
            float st = fmaxf(tm, 0.f) - fmaxf(ntm, 0.f);
            float r0 = fmaxf(st, 0.f);
            float gr0;
            if (r0 <= A.up[mo + t]) {
                gr0 = gxt;
            } else {
                A.g_up[mo + t] += gxt;
                gr0 = 0.f;
            }
            float gst = st > 0.f ? gr0 : 0.f;
            float gtm = tm > 0.f ? gst : 0.f;
            float gntm = ntm > 0.f ? -gst : 0.f;
            float gtt = gtm - gntm;
            float gthr = -gtm - gntm;
            float gnum = gtt * inv;
            float ginv = gtt * num + gthr * A.l1[mo + t];
            A.g_l1[mo + t] += gthr * inv;
            A.g_qd[mo + t] += ginv * (-inv * inv);
            A.g_q[mo + t] -= gnum;
            grho += gnum * (z[t] - y[t]) + ginv * (-inv * inv); // num = ρ(z−y)−q, inv = 1/(qd+ρ)
            float gzmy = A.rho * gnum;
            gz[t] = gzmy;
            gy[t] = gyt - gzmy;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nv; i += blockDim.x) A.g_h[mo + i] = gz[i];
    for (int i = threadIdx.x; i < RMN; i += blockDim.x) A.g_rm[(size_t)m * RMN + i] = s_grm[i];
    const float grho_tot = block_sum(grho, red);
    if (threadIdx.x == 0) A.g_rho[m] = grho_tot;
}

// ─────────────────────── 3. encoder / decoder helpers ───────────────────────

__device__ __forceinline__ float gelu_f(float x) {
    const float GC = 0.7978845608028654f, GA = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(GC * (x + GA * x * x * x)));
}
__device__ __forceinline__ float gelu_g(float x) {
    const float GC = 0.7978845608028654f, GA = 0.044715f;
    float u = GC * (x + GA * x * x * x);
    float t = tanhf(u);
    float du = GC * (1.0f + 3.0f * GA * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}
__device__ __forceinline__ float softplus_f(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// y = rmsnorm(x)·s ; rinv[r] = 1/sqrt(mean x² + eps)   (thread per row)
extern "C" __global__ void rmsnorm_fwd_f32(const float* x, const float* s, float* y, float* rinv, int R, int D, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* xr = x + (size_t)r * D;
    float ms = 0.f;
    for (int i = 0; i < D; ++i) ms += xr[i] * xr[i];
    ms /= (float)D;
    float inv = 1.0f / sqrtf(ms + eps);
    rinv[r] = inv;
    for (int i = 0; i < D; ++i) y[(size_t)r * D + i] = xr[i] * inv * s[i];
}

// gx (optional, overwrite) and per-row scale-grad terms gs_rows[r,i] = gy·x·rinv
extern "C" __global__ void rmsnorm_bwd_f32(const float* x, const float* s, const float* rinv, const float* gy, float* gx,
                                           float* gs_rows, int R, int D) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* xr = x + (size_t)r * D;
    const float* gr = gy + (size_t)r * D;
    float inv = rinv[r];
    float dot = 0.f;
    for (int i = 0; i < D; ++i) dot += gr[i] * s[i] * xr[i];
    float coef = inv * inv * inv / (float)D * dot;
    for (int i = 0; i < D; ++i) {
        if (gx) gx[(size_t)r * D + i] = inv * s[i] * gr[i] - coef * xr[i];
        gs_rows[(size_t)r * D + i] = gr[i] * xr[i] * inv;
    }
}

// y = LN(x)·s + b ; mean/rstd per row   (thread per row)
extern "C" __global__ void layernorm_fwd_f32(const float* x, const float* s, const float* b, float* y, float* mean,
                                             float* rstd, int R, int D, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* xr = x + (size_t)r * D;
    float mu = 0.f;
    for (int i = 0; i < D; ++i) mu += xr[i];
    mu /= (float)D;
    float var = 0.f;
    for (int i = 0; i < D; ++i) var += (xr[i] - mu) * (xr[i] - mu);
    var /= (float)D;
    float inv = 1.0f / sqrtf(var + eps);
    mean[r] = mu;
    rstd[r] = inv;
    for (int i = 0; i < D; ++i) y[(size_t)r * D + i] = (xr[i] - mu) * inv * s[i] + b[i];
}

// gx (+= when acc) ; gs_rows[r,i] = gy·xhat (bias grad = column-sum of gy)
extern "C" __global__ void layernorm_bwd_f32(const float* x, const float* s, const float* mean, const float* rstd,
                                             const float* gy, float* gx, float* gs_rows, int R, int D, int acc) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* xr = x + (size_t)r * D;
    const float* gr = gy + (size_t)r * D;
    float mu = mean[r], inv = rstd[r];
    float mgs = 0.f, mgsx = 0.f;
    for (int i = 0; i < D; ++i) {
        float xh = (xr[i] - mu) * inv;
        float gs = gr[i] * s[i];
        mgs += gs;
        mgsx += gs * xh;
        gs_rows[(size_t)r * D + i] = gr[i] * xh;
    }
    mgs /= (float)D;
    mgsx /= (float)D;
    for (int i = 0; i < D; ++i) {
        float xh = (xr[i] - mu) * inv;
        float v = inv * (gr[i] * s[i] - mgs - xh * mgsx);
        size_t o = (size_t)r * D + i;
        gx[o] = acc ? gx[o] + v : v;
    }
}

// y[r, c] += b[c]
extern "C" __global__ void bias_add_f32(float* y, const float* b, int R, int M) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= R * M) return;
    y[t] += b[t % M];
}

// mode 0: gelu ; 1: softplus ; 2: softplus + add
extern "C" __global__ void act_fwd_f32(const float* x, float* y, int n, int mode, float add) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v = x[t];
    y[t] = mode == 0 ? gelu_f(v) : softplus_f(v) + (mode == 2 ? add : 0.f);
}

// g_pre = g · act'(pre)   mode 0: gelu' ; 1: sigmoid (softplus')
extern "C" __global__ void act_bwd_f32(const float* pre, const float* g, float* gpre, int n, int mode) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v = pre[t];
    gpre[t] = g[t] * (mode == 0 ? gelu_g(v) : sigmoid_f(v));
}

// out[c] (+)= Σ_r x[r, c]   (block per column, fixed-order tree reduction)
extern "C" __global__ void colsum_f32(const float* x, float* out, int R, int M, int acc) {
    __shared__ float red[64];
    int col = blockIdx.x;
    float s = 0.f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) s += x[(size_t)r * M + col];
    for (int o = warpSize / 2; o > 0; o >>= 1) s += __shfl_down(s, o);
    int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
    if (lane == 0) red[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        int nw = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 0; i < nw; ++i) t += red[i];
        out[col] = acc ? out[col] + t : t;
    }
}

// y[i] += x[i]
extern "C" __global__ void add_inplace_f32(float* y, const float* x, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) y[t] += x[t];
}

// Decoder input rows ordered (maze, window, agent): cat = [patch[m,n] | xw[m,w,n]]
extern "C" __global__ void dec_cat_f32(const float* patch, const float* xw, float* cat, int B, int W, int N, int P, int D) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int width = P + D;
    if (t >= B * W * N * width) return;
    int row = t / width, col = t % width;
    int n = row % N, m = row / (W * N);
    cat[t] = col < P ? patch[((size_t)m * N + n) * P + col] : xw[(size_t)row * D + (col - P)];
}

// gx[row, j] = gcat[row, P + j]
extern "C" __global__ void dec_cat_grad_x_f32(const float* gcat, float* gx, int rows, int P, int D) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * D) return;
    int row = t / D, j = t % D;
    gx[t] = gcat[(size_t)row * (P + D) + P + j];
}

// Softmax-CE over rows of logits[R, C] vs tgt[R]: glog = scale·(softmax − onehot),
// loss_rows[r] = lse − logit[tgt]. Matches the tape's SoftmaxCe exactly per row.
extern "C" __global__ void softmax_ce_f32(const float* logits, const int* tgt, float* glog, float* loss_rows, int R, int C,
                                          float scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float* row = logits + (size_t)r * C;
    float m = -3.402823466e+38f;
    for (int c = 0; c < C; ++c) m = fmaxf(m, row[c]);
    float sum = 0.f;
    for (int c = 0; c < C; ++c) sum += expf(row[c] - m);
    int tg = tgt[r];
    loss_rows[r] = m + logf(sum) - row[tg];
    for (int c = 0; c < C; ++c) {
        float sm = expf(row[c] - m) / sum;
        glog[(size_t)r * C + c] = scale * (sm - (c == tg ? 1.f : 0.f));
    }
}
