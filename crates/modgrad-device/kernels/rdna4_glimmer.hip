// kernels/rdna4_glimmer.hip — RDNA 4 (gfx1201, Wave32) Glimmer inference kernels.
// Compiled standalone with `hipcc --genco --offload-arch=<arch> -O3` and loaded at
// runtime via `hipModuleLoadData` in `src/backend/rdna4_hip.rs`.
//
// Zero static __device__ globals (stateless scratch pointers for HIP-Graph safety).
// Portable Wave32 FMA fallbacks compile cleanly on gfx1102/gfx1201; WMMA 16x16x16
// entry points are emitted under `#if defined(__gfx1201__)`.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWave = 32;
constexpr int kWavesPerBlk = 4;
constexpr int kMaxMReg = 16;
constexpr int kMaxRegD = 8;
constexpr int kMaxChunk = 16;
constexpr int kD128 = 128;
constexpr int kD128Threads = 256;
constexpr int kD128RowsPerWave = 16;
constexpr int kLmThreads = 256;
constexpr int kLmWarps = kLmThreads / kWave;
constexpr int kMaxTopK = 64;
constexpr int kMaxSharedX = 8192;
constexpr int kMaxTreeNodes = 16;

__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    union {
        uint16_t u;
        _Float16 f;
    } v;
    v.u = b;
    return static_cast<float>(v.f);
}

__device__ __forceinline__ _Float16 f16_to_h(uint16_t b) {
    union {
        uint16_t u;
        _Float16 f;
    } v;
    v.u = b;
    return v.f;
}

__device__ __forceinline__ float wave_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, kWave);
    }
    return v;
}

__device__ __forceinline__ float wave_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, kWave);
    }
    return v;
}

__device__ __forceinline__ float fma32(float a, float b, float c) {
#if defined(__gfx1201__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

__device__ __forceinline__ float neg_inf() {
    return -__builtin_inff();
}

__device__ __forceinline__ bool better(float va, int32_t ia, float vb, int32_t ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ int worst_slot(const float* v, const int32_t* id, int k) {
    int w = 0;
    for (int i = 1; i < k; ++i) {
        if (better(v[w], id[w], v[i], id[i])) {
            w = i;
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// 1. Packed 4-bit Q4_K / IQ4-LUT GEMV & small-batch GEMM (M=1..16)
// ---------------------------------------------------------------------------

template <bool IS_IQ4>
__device__ __forceinline__ void quant_gemv_fma_impl(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K, int use_vec16)
{
    __shared__ float s_lut[16];
    if constexpr (IS_IQ4) {
        if (threadIdx.x < 16) {
            s_lut[threadIdx.x] = lut16[threadIdx.x];
        }
        __syncthreads();
    }

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * kWavesPerBlk + wave;
    if (n >= N) return;

    const uint8_t* w_row = w_qs + static_cast<size_t>(n) * (K >> 1);
    const uint16_t* s_row = w_scales_f16 + static_cast<size_t>(n) * ((K + 31) >> 5);
    const uint16_t* m_row = IS_IQ4 ? nullptr : (w_mins_f16 + static_cast<size_t>(n) * ((K + 31) >> 5));

    for (int m0 = 0; m0 < M; m0 += kMaxMReg) {
        const int mc = (M - m0 < kMaxMReg) ? (M - m0) : kMaxMReg;
        float acc[kMaxMReg];
        #pragma unroll
        for (int mi = 0; mi < kMaxMReg; ++mi) acc[mi] = 0.0f;

        if (use_vec16 && (K & 31) == 0) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            const int nblk = K >> 5;
            const bool x_aligned = ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
            if (lane < nblk) {
                uint4 qv = wv[lane];
                float d = f16_to_f32(s_row[lane]);
                float mn = IS_IQ4 ? 0.0f : f16_to_f32(m_row[lane]);
                for (int blk = lane; blk < nblk; blk += kWave) {
                    const int next_blk = blk + kWave;
                    uint4 qv_next{};
                    float d_next = 0.0f;
                    float mn_next = 0.0f;
                    if (next_blk < nblk) {
                        qv_next = wv[next_blk];
                        d_next = f16_to_f32(s_row[next_blk]);
                        mn_next = IS_IQ4 ? 0.0f : f16_to_f32(m_row[next_blk]);
                    }
                    const uint32_t words[4] = { qv.x, qv.y, qv.z, qv.w };
                    float w_reg[32];
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t p = words[wi];
                        #pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            uint8_t b = static_cast<uint8_t>((p >> (bi * 8)) & 0xFFu);
                            int idx = (wi << 3) + (bi << 1);
                            if constexpr (IS_IQ4) {
                                w_reg[idx] = d * s_lut[b & 0x0Fu];
                                w_reg[idx + 1] = d * s_lut[(b >> 4) & 0x0Fu];
                            } else {
                                w_reg[idx] = d * static_cast<float>(b & 0x0Fu) - mn;
                                w_reg[idx + 1] = d * static_cast<float>((b >> 4) & 0x0Fu) - mn;
                            }
                        }
                    }
                    const int kb = blk << 5;
                    if (x_aligned) {
                        for (int mi = 0; mi < mc; ++mi) {
                            const uint4* xvp = reinterpret_cast<const uint4*>(
                                x_f16 + static_cast<size_t>(m0 + mi) * K + kb);
                            const uint4 x0 = xvp[0];
                            const uint4 x1 = xvp[1];
                            const uint4 x2 = xvp[2];
                            const uint4 x3 = xvp[3];
                            const uint4 xv_arr[4] = { x0, x1, x2, x3 };
                            float s = acc[mi];
                            #pragma unroll
                            for (int vi = 0; vi < 4; ++vi) {
                                const uint4 xv = xv_arr[vi];
                                const int base = vi << 3;
                                s = fmaf(w_reg[base + 0], f16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)), s);
                                s = fmaf(w_reg[base + 1], f16_to_f32(static_cast<uint16_t>(xv.x >> 16)), s);
                                s = fmaf(w_reg[base + 2], f16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)), s);
                                s = fmaf(w_reg[base + 3], f16_to_f32(static_cast<uint16_t>(xv.y >> 16)), s);
                                s = fmaf(w_reg[base + 4], f16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu)), s);
                                s = fmaf(w_reg[base + 5], f16_to_f32(static_cast<uint16_t>(xv.z >> 16)), s);
                                s = fmaf(w_reg[base + 6], f16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu)), s);
                                s = fmaf(w_reg[base + 7], f16_to_f32(static_cast<uint16_t>(xv.w >> 16)), s);
                            }
                            acc[mi] = s;
                        }
                    } else {
                        for (int mi = 0; mi < mc; ++mi) {
                            const uint16_t* xp = x_f16 + static_cast<size_t>(m0 + mi) * K + kb;
                            float s = acc[mi];
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) s = fmaf(w_reg[j], f16_to_f32(xp[j]), s);
                            acc[mi] = s;
                        }
                    }
                    qv = qv_next;
                    d = d_next;
                    mn = mn_next;
                }
            }
        } else {
            for (int k = lane * 2; k < K; k += kWave * 2) {
                const uint8_t b = w_row[k >> 1];
                const int blk = k >> 5;
                const float d = f16_to_f32(s_row[blk]);
                const float w0 = IS_IQ4 ? (d * s_lut[b & 0x0Fu])
                                        : (d * static_cast<float>(b & 0x0Fu) - f16_to_f32(m_row[blk]));
                const float w1 = IS_IQ4 ? (d * s_lut[(b >> 4) & 0x0Fu])
                                        : (d * static_cast<float>((b >> 4) & 0x0Fu) - f16_to_f32(m_row[blk]));
                for (int mi = 0; mi < mc; ++mi) {
                    const uint16_t* xp = x_f16 + static_cast<size_t>(m0 + mi) * K + k;
                    float s = fmaf(w0, f16_to_f32(xp[0]), acc[mi]);
                    if (k + 1 < K) s = fmaf(w1, f16_to_f32(xp[1]), s);
                    acc[mi] = s;
                }
            }
        }
        for (int mi = 0; mi < mc; ++mi) {
            float tot = wave_sum_down(acc[mi]);
            if (lane == 0) y_f32[static_cast<size_t>(m0 + mi) * N + n] = tot;
        }
    }
}

#if defined(__gfx1201__)
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef float float8_t __attribute__((ext_vector_type(8)));

template <bool IS_IQ4>
__device__ __forceinline__ void quant_wmma_16x16_gfx12_impl(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K)
{
    __shared__ _Float16 s_x[16][16];
    __shared__ float s_lut[16];
    const int lane = threadIdx.x & 31;
    const int lw = lane & 15;
    const int lg = lane >> 4;
    if constexpr (IS_IQ4) {
        if (lane < 16) s_lut[lane] = lut16[lane];
    }

    const int wn = blockIdx.x * 16 + lw;
    const int m0 = blockIdx.y * 16;
    const uint8_t* w_row = w_qs + static_cast<size_t>(wn) * (K >> 1);
    const uint16_t* s_row = w_scales_f16 + static_cast<size_t>(wn) * ((K + 31) >> 5);
    const uint16_t* m_row = IS_IQ4 ? nullptr : (w_mins_f16 + static_cast<size_t>(wn) * ((K + 31) >> 5));

    float8_t c_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += 16) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int gm = m0 + lw;
            s_x[lw][lg * 8 + e] = (gm < M)
                ? f16_to_h(x_f16[static_cast<size_t>(gm) * K + kt + lg * 8 + e])
                : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        half8_t a_frag, b_frag;
        #pragma unroll
        for (int e = 0; e < 8; ++e) a_frag[e] = s_x[lw][lg * 8 + e];

        const int ks = kt + lg * 8;
        const int blk = ks >> 5;
        const float d = f16_to_f32(s_row[blk]);
        const float mn = IS_IQ4 ? 0.0f : f16_to_f32(m_row[blk]);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(w_row + (ks >> 1));
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            uint8_t b = static_cast<uint8_t>((packed >> (bi * 8)) & 0xFFu);
            if constexpr (IS_IQ4) {
                b_frag[bi * 2] = static_cast<_Float16>(d * s_lut[b & 0x0Fu]);
                b_frag[bi * 2 + 1] = static_cast<_Float16>(d * s_lut[(b >> 4) & 0x0Fu]);
            } else {
                b_frag[bi * 2] = static_cast<_Float16>(d * static_cast<float>(b & 0x0Fu) - mn);
                b_frag[bi * 2 + 1] = static_cast<_Float16>(d * static_cast<float>((b >> 4) & 0x0Fu) - mn);
            }
        }
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int gm = m0 + lg * 8 + e;
        if (gm < M) y_f32[static_cast<size_t>(gm) * N + wn] = c_frag[e];
    }
}
#endif

// ---------------------------------------------------------------------------
// 2. Q4 / Q8 KV Flash-Decoding (GQA, optional sliding window)
// ---------------------------------------------------------------------------

template <bool IS_Q4>
__device__ __forceinline__ void kv_flash_decode_fma_impl(
    const uint16_t* __restrict__ q_f16,
    const void* __restrict__ k_quant,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ k_min_f16,
    const void* __restrict__ v_quant,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    const int qh = blockIdx.x;
    const int qi = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (qh >= num_q_heads || qi >= q_len) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int q_pos = kv_len - q_len + qi;
    int t0 = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int t1 = (q_pos + 1 < kv_len) ? (q_pos + 1) : kv_len;

    const uint16_t* q_ptr = q_f16 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
    float* o_ptr = out_f32 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
    const int iters = (head_dim + kWave - 1) / kWave;

    float q_reg[kMaxRegD];
    float o_acc[kMaxRegD];
    #pragma unroll
    for (int r = 0; r < kMaxRegD; ++r) {
        int d = lane + r * kWave;
        q_reg[r] = (d < head_dim) ? f16_to_f32(q_ptr[d]) : 0.0f;
        o_acc[r] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    const int d_stride = IS_Q4 ? (head_dim >> 1) : head_dim;
    const size_t tok_stride = static_cast<size_t>(num_kv_heads) * d_stride;
    const size_t head_off = static_cast<size_t>(kvh) * d_stride;

    for (int t = t0; t < t1; ++t) {
        const size_t base = static_cast<size_t>(t) * tok_stride + head_off;
        const size_t si = static_cast<size_t>(t) * num_kv_heads + kvh;
        const float ks = f16_to_f32(k_scale_f16[si]);
        const float vs = f16_to_f32(v_scale_f16[si]);
        const float km = IS_Q4 ? f16_to_f32(k_min_f16[si]) : 0.0f;
        const float vm = IS_Q4 ? f16_to_f32(v_min_f16[si]) : 0.0f;

        float dot = 0.0f;
        for (int r = 0; r < iters; ++r) {
            int d = lane + r * kWave;
            if (d < head_dim) {
                float kv;
                if constexpr (IS_Q4) {
                    uint8_t b = reinterpret_cast<const uint8_t*>(k_quant)[base + (d >> 1)];
                    int nib = (d & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
                    kv = ks * static_cast<float>(nib) - km;
                } else {
                    kv = static_cast<float>(reinterpret_cast<const int8_t*>(k_quant)[base + d]) * ks;
                }
                dot = fmaf(q_reg[r], kv, dot);
            }
        }
        const float score = wave_sum_all(dot) * sm_scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        for (int r = 0; r < iters; ++r) {
            int d = lane + r * kWave;
            if (d < head_dim) {
                float vv;
                if constexpr (IS_Q4) {
                    uint8_t b = reinterpret_cast<const uint8_t*>(v_quant)[base + (d >> 1)];
                    int nib = (d & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
                    vv = vs * static_cast<float>(nib) - vm;
                } else {
                    vv = static_cast<float>(reinterpret_cast<const int8_t*>(v_quant)[base + d]) * vs;
                }
                o_acc[r] = fmaf(p, vv, o_acc[r] * alpha);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (int r = 0; r < iters; ++r) {
        int d = lane + r * kWave;
        if (d < head_dim) o_ptr[d] = o_acc[r] * inv_l;
    }
}

#if defined(__gfx1201__)
template <bool IS_Q4>
__device__ __forceinline__ void kv_flash_decode_wmma_gfx12_impl(
    const uint16_t* __restrict__ q_f16,
    const void* __restrict__ k_quant,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ k_min_f16,
    const void* __restrict__ v_quant,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    __shared__ _Float16 s_q[16][128], s_k[16][128], s_v[16][128], s_p[16][16];
    __shared__ float s_sc[16][16], s_o[16][128], s_m[16], s_l[16];

    const int qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    const int lane = threadIdx.x & 31, lw = lane & 15, lg = lane >> 4;
    const int kvh = qh / (num_q_heads / num_kv_heads);

    for (int qi = 0; qi < 16; ++qi) {
        for (int d = lane; d < head_dim; d += kWave) {
            s_q[qi][d] = (qi < q_len)
                ? f16_to_h(q_f16[(static_cast<size_t>(qi) * num_q_heads + qh) * head_dim + d])
                : static_cast<_Float16>(0.0f);
            s_o[qi][d] = 0.0f;
        }
    }
    if (lane < 16) {
        s_m[lane] = -INFINITY;
        s_l[lane] = 0.0f;
    }
    __syncthreads();

    int t_start = 0;
    if (sliding_window > 0 && (kv_len - q_len) + 1 > sliding_window) {
        t_start = (((kv_len - q_len) + 1 - sliding_window) / 16) * 16;
    }

    const int d_stride = IS_Q4 ? (head_dim >> 1) : head_dim;
    const size_t tok_stride = static_cast<size_t>(num_kv_heads) * d_stride;
    const size_t head_off = static_cast<size_t>(kvh) * d_stride;

    for (int tb = t_start; tb < kv_len; tb += 16) {
        for (int ti = 0; ti < 16; ++ti) {
            int t = tb + ti;
            if (t < kv_len) {
                size_t base = static_cast<size_t>(t) * tok_stride + head_off;
                size_t si = static_cast<size_t>(t) * num_kv_heads + kvh;
                float ks = f16_to_f32(k_scale_f16[si]);
                float vs = f16_to_f32(v_scale_f16[si]);
                float km = IS_Q4 ? f16_to_f32(k_min_f16[si]) : 0.0f;
                float vm = IS_Q4 ? f16_to_f32(v_min_f16[si]) : 0.0f;
                for (int d = lane; d < head_dim; d += kWave) {
                    if constexpr (IS_Q4) {
                        uint8_t kb = reinterpret_cast<const uint8_t*>(k_quant)[base + (d >> 1)];
                        uint8_t vb = reinterpret_cast<const uint8_t*>(v_quant)[base + (d >> 1)];
                        int kn = (d & 1) ? ((kb >> 4) & 0x0F) : (kb & 0x0F);
                        int vn = (d & 1) ? ((vb >> 4) & 0x0F) : (vb & 0x0F);
                        s_k[ti][d] = static_cast<_Float16>(ks * static_cast<float>(kn) - km);
                        s_v[ti][d] = static_cast<_Float16>(vs * static_cast<float>(vn) - vm);
                    } else {
                        s_k[ti][d] = static_cast<_Float16>(static_cast<float>(reinterpret_cast<const int8_t*>(k_quant)[base + d]) * ks);
                        s_v[ti][d] = static_cast<_Float16>(static_cast<float>(reinterpret_cast<const int8_t*>(v_quant)[base + d]) * vs);
                    }
                }
            } else {
                for (int d = lane; d < head_dim; d += kWave) {
                    s_k[ti][d] = 0;
                    s_v[ti][d] = 0;
                }
            }
        }
        __syncthreads();

        float8_t sf = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int dt = 0; dt < head_dim; dt += 16) {
            half8_t af, bf;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                af[e] = s_q[lw][dt + lg * 8 + e];
                bf[e] = s_k[lw][dt + lg * 8 + e];
            }
            sf = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, sf);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int qi = lg * 8 + e;
            int t = tb + lw;
            int q_pos = kv_len - q_len + qi;
            bool ok = (qi < q_len) && (t < kv_len) && (t <= q_pos)
                      && (sliding_window <= 0 || t > q_pos - sliding_window);
            s_sc[qi][lw] = ok ? (sf[e] * sm_scale) : -INFINITY;
        }
        __syncthreads();

        if (lane < q_len) {
            float tmax = -INFINITY;
            for (int ti = 0; ti < 16; ++ti) tmax = fmaxf(tmax, s_sc[lane][ti]);
            float mold = s_m[lane];
            float mnew = fmaxf(mold, tmax);
            float alpha = (mold == -INFINITY || mnew == -INFINITY) ? 0.0f : expf(mold - mnew);
            float tsum = 0.0f;
            for (int ti = 0; ti < 16; ++ti) {
                float p = (s_sc[lane][ti] == -INFINITY) ? 0.0f : expf(s_sc[lane][ti] - mnew);
                s_p[lane][ti] = static_cast<_Float16>(p);
                tsum += p;
            }
            s_l[lane] = s_l[lane] * alpha + tsum;
            s_m[lane] = mnew;
            s_sc[lane][0] = alpha;
        } else if (lane < 16) {
            for (int ti = 0; ti < 16; ++ti) s_p[lane][ti] = 0;
            s_sc[lane][0] = 1.0f;
        }
        __syncthreads();

        for (int dt = 0; dt < head_dim; dt += 16) {
            half8_t pf, vf;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                pf[e] = s_p[lw][lg * 8 + e];
                vf[e] = s_v[lg * 8 + e][dt + lw];
            }
            float8_t pvf = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            pvf = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, pvf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int qi = lg * 8 + e;
                if (qi < q_len) {
                    s_o[qi][dt + lw] = s_o[qi][dt + lw] * s_sc[qi][0] + pvf[e];
                }
            }
        }
        __syncthreads();
    }

    for (int qi = 0; qi < q_len; ++qi) {
        float inv_l = (s_l[qi] > 0.0f) ? (1.0f / s_l[qi]) : 0.0f;
        float* op = out_f32 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
        for (int d = lane; d < head_dim; d += kWave) op[d] = s_o[qi][d] * inv_l;
    }
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// Exported extern "C" __global__ entry points for hipModuleGetFunction
// ---------------------------------------------------------------------------

extern "C" __global__ void rdna4_q4k_gemv_fma_f16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K, int use_vec16)
{
    quant_gemv_fma_impl<false>(w_qs, w_scales_f16, w_mins_f16, nullptr, x_f16, y_f32, M, N, K, use_vec16);
}

extern "C" __global__ void rdna4_iq4_gemv_fma_f16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K, int use_vec16)
{
    quant_gemv_fma_impl<true>(w_qs, w_scales_f16, nullptr, lut16, x_f16, y_f32, M, N, K, use_vec16);
}

extern "C" __global__ void rdna4_q8_kv_flash_decode_fma_f16(
    const uint16_t* __restrict__ q_f16,
    const int8_t* __restrict__ k_q8,
    const uint16_t* __restrict__ k_scale_f16,
    const int8_t* __restrict__ v_q8,
    const uint16_t* __restrict__ v_scale_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    kv_flash_decode_fma_impl<false>(
        q_f16, k_q8, k_scale_f16, nullptr, v_q8, v_scale_f16, nullptr, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
}

extern "C" __global__ void rdna4_q4_kv_flash_decode_fma_f16(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_q4,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ k_min_f16,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    kv_flash_decode_fma_impl<true>(
        q_f16, k_q4, k_scale_f16, k_min_f16, v_q4, v_scale_f16, v_min_f16, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
}

#if defined(__gfx1201__)
extern "C" __global__ void rdna4_q4k_gemm_wmma_f16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K)
{
    quant_wmma_16x16_gfx12_impl<false>(w_qs, w_scales_f16, w_mins_f16, nullptr, x_f16, y_f32, M, N, K);
}

extern "C" __global__ void rdna4_iq4_gemm_wmma_f16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K)
{
    quant_wmma_16x16_gfx12_impl<true>(w_qs, w_scales_f16, nullptr, lut16, x_f16, y_f32, M, N, K);
}

extern "C" __global__ void rdna4_q8_kv_flash_decode_wmma_f16(
    const uint16_t* __restrict__ q_f16,
    const int8_t* __restrict__ k_q8,
    const uint16_t* __restrict__ k_scale_f16,
    const int8_t* __restrict__ v_q8,
    const uint16_t* __restrict__ v_scale_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    kv_flash_decode_wmma_gfx12_impl<false>(
        q_f16, k_q8, k_scale_f16, nullptr, v_q8, v_scale_f16, nullptr, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
}

extern "C" __global__ void rdna4_q4_kv_flash_decode_wmma_f16(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_q4,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ k_min_f16,
    const uint8_t* __restrict__ v_q4,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale)
{
    kv_flash_decode_wmma_gfx12_impl<true>(
        q_f16, k_q4, k_scale_f16, k_min_f16, v_q4, v_scale_f16, v_min_f16, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
}
#endif

// ---------------------------------------------------------------------------
// 3. Fused Wave32 Gated DeltaNet (D=128 VGPR-resident + generic)
// ---------------------------------------------------------------------------

#if defined(__gfx1201__)
__launch_bounds__(kD128Threads, 2)
#else
__launch_bounds__(kD128Threads, 1)
#endif
extern "C" __global__ void rdna4_deltanet_chunk_d128_f32(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int chunk_len, int num_heads)
{
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __align__(16) __shared__ float s_q[kMaxChunk][kD128];
    __align__(16) __shared__ float s_k[kMaxChunk][kD128];
    __align__(16) __shared__ float s_v[kMaxChunk][kD128];
    __shared__ float s_g[kMaxChunk], s_b[kMaxChunk];

    const int head_stride = num_heads * kD128;
    for (int idx = tid; idx < chunk_len * kD128; idx += kD128Threads) {
        int t = idx >> 7, d = idx & 127;
        size_t gi = static_cast<size_t>(t) * head_stride + h * kD128 + d;
        s_q[t][d] = q[gi];
        s_k[t][d] = k[gi];
        s_v[t][d] = v[gi];
    }
    if (tid < chunk_len) {
        s_g[tid] = gate[tid * num_heads + h];
        s_b[tid] = beta[tid * num_heads + h];
    }
    __syncthreads();

    const int row0 = wave * kD128RowsPerWave;
    float4* sh4 = reinterpret_cast<float4*>(state + static_cast<size_t>(h) * kD128 * kD128);
    float4 s_reg[kD128RowsPerWave];
    #pragma unroll
    for (int r = 0; r < kD128RowsPerWave; ++r) {
        s_reg[r] = sh4[(row0 + r) * kWave + lane];
    }

    for (int t = 0; t < chunk_len; ++t) {
        const float gt = s_g[t], bt = s_b[t];
        const float4 kr = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4 qr = reinterpret_cast<const float4*>(s_q[t])[lane];
        float* ot = out + static_cast<size_t>(t) * head_stride + h * kD128;

        #pragma unroll
        for (int r = 0; r < kD128RowsPerWave; ++r) {
            const int i = row0 + r;
            float4 s = s_reg[r];
            s.x *= gt;
            s.y *= gt;
            s.z *= gt;
            s.w *= gt;
            float vp = fma32(s.w, kr.w, fma32(s.z, kr.z, fma32(s.y, kr.y, s.x * kr.x)));
            const float delta = bt * (s_v[t][i] - wave_sum_all(vp));
            s.x = fma32(delta, kr.x, s.x);
            s.y = fma32(delta, kr.y, s.y);
            s.z = fma32(delta, kr.z, s.z);
            s.w = fma32(delta, kr.w, s.w);
            float acc = fma32(s.w, qr.w, fma32(s.z, qr.z, fma32(s.y, qr.y, s.x * qr.x)));
            const float o = wave_sum_all(acc);
            s_reg[r] = s;
            if (lane == 0) ot[i] = o;
        }
    }
    #pragma unroll
    for (int r = 0; r < kD128RowsPerWave; ++r) {
        sh4[(row0 + r) * kWave + lane] = s_reg[r];
    }
}

extern "C" __global__ void rdna4_deltanet_chunk_generic_f32(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int chunk_len, int num_heads, int head_dim)
{
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_dim;
    float* s_v = smem + 2 * head_dim;
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, nwaves = blockDim.x >> 5, lane = tid & 31;
    const size_t head_stride = static_cast<size_t>(num_heads) * head_dim;
    float* sh = state + static_cast<size_t>(h) * head_dim * head_dim;

    for (int t = 0; t < chunk_len; ++t) {
        size_t vb = static_cast<size_t>(t) * head_stride + h * head_dim;
        for (int idx = tid; idx < head_dim; idx += blockDim.x) {
            s_q[idx] = q[vb + idx];
            s_k[idx] = k[vb + idx];
            s_v[idx] = v[vb + idx];
        }
        __syncthreads();
        const float gt = gate[static_cast<size_t>(t) * num_heads + h];
        const float bt = beta[static_cast<size_t>(t) * num_heads + h];
        float* ot = out + vb;

        for (int i = wave; i < head_dim; i += nwaves) {
            float* row = sh + static_cast<size_t>(i) * head_dim;
            float vp = 0.0f;
            for (int j = lane; j < head_dim; j += kWave) {
                float s = row[j] * gt;
                row[j] = s;
                vp = fma32(s, s_k[j], vp);
            }
            const float delta = bt * (s_v[i] - wave_sum_all(vp));
            float acc = 0.0f;
            for (int j = lane; j < head_dim; j += kWave) {
                float s = fma32(delta, s_k[j], row[j]);
                row[j] = s;
                acc = fma32(s, s_q[j], acc);
            }
            const float o = wave_sum_all(acc);
            if (lane == 0) ot[i] = o;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. Q8 lm_head Top-K (stateless scratch), DFlash-2 tree verify, FP64 RoPE
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(kLmThreads) void rdna4_lm_head_stage1_q8(
    const int8_t* __restrict__ w_q8,
    const uint16_t* __restrict__ w_scale_f16,
    const uint16_t* __restrict__ x_f16,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_vals,
    int vocab_size, int hidden_dim, int top_k)
{
    __align__(16) __shared__ float s_x[kMaxSharedX];
    __shared__ float s_wval[kLmWarps][kMaxTopK];
    __shared__ int32_t s_wid[kLmWarps][kMaxTopK];
    __shared__ float s_red_val[kLmWarps];
    __shared__ int32_t s_red_id[kLmWarps];
    __shared__ int32_t s_red_idx[kLmWarps];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const bool use_sx = (hidden_dim <= kMaxSharedX);
    const bool x_vec16 = ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u) && ((hidden_dim & 7) == 0);
    if (use_sx) {
        if (x_vec16) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
            float4* sx4 = reinterpret_cast<float4*>(s_x);
            const int nxv = hidden_dim >> 3;
            for (int vi = tid; vi < nxv; vi += kLmThreads) {
                const uint4 x = xv[vi];
                sx4[(vi << 1) + 0] = make_float4(
                    f16_to_f32(static_cast<uint16_t>(x.x & 0xFFFFu)),
                    f16_to_f32(static_cast<uint16_t>(x.x >> 16)),
                    f16_to_f32(static_cast<uint16_t>(x.y & 0xFFFFu)),
                    f16_to_f32(static_cast<uint16_t>(x.y >> 16)));
                sx4[(vi << 1) + 1] = make_float4(
                    f16_to_f32(static_cast<uint16_t>(x.z & 0xFFFFu)),
                    f16_to_f32(static_cast<uint16_t>(x.z >> 16)),
                    f16_to_f32(static_cast<uint16_t>(x.w & 0xFFFFu)),
                    f16_to_f32(static_cast<uint16_t>(x.w >> 16)));
            }
        } else {
            for (int c = tid; c < hidden_dim; c += kLmThreads) s_x[c] = f16_to_f32(x_f16[c]);
        }
    }
    for (int i = lane; i < top_k; i += kWave) {
        s_wval[wid][i] = neg_inf();
        s_wid[wid][i] = -1;
    }
    __syncthreads();

    #define DOT_I8X4_F4(word, sv, acc_v)                                                        \
        do {                                                                                    \
            const uint32_t _w = (word);                                                         \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_w & 0xFFu)), (sv).x, acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_w >> 8) & 0xFFu)), (sv).y, acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_w >> 16) & 0xFFu)), (sv).z, acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_w >> 24)), (sv).w, acc_v);   \
        } while (0)

    #define DOT_I8X8_U4(w0, w1, xv, acc_v)                                                      \
        do {                                                                                    \
            const uint32_t _a = (w0);                                                           \
            const uint32_t _b = (w1);                                                           \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_a & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).x & 0xFFFFu)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_a >> 8) & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).x >> 16)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_a >> 16) & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).y & 0xFFFFu)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_a >> 24)), f16_to_f32(static_cast<uint16_t>((xv).y >> 16)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_b & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).z & 0xFFFFu)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_b >> 8) & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).z >> 16)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>((_b >> 16) & 0xFFu)), f16_to_f32(static_cast<uint16_t>((xv).w & 0xFFFFu)), acc_v); \
            (acc_v) = fmaf(static_cast<float>(static_cast<int8_t>(_b >> 24)), f16_to_f32(static_cast<uint16_t>((xv).w >> 16)), acc_v); \
        } while (0)

    const bool vec16 = (((reinterpret_cast<uintptr_t>(w_q8)) & 15u) == 0u) && ((hidden_dim & 15) == 0);
    const int gwarp = blockIdx.x * kLmWarps + wid;
    const int twarps = gridDim.x * kLmWarps;
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    int wp = 0;
    float wv = neg_inf();
    int32_t wi = -1;

    for (int v = gwarp; v < vocab_size; v += twarps) {
        const int8_t* row = w_q8 + static_cast<int64_t>(v) * hidden_dim;
        float acc = 0.0f;
        if (vec16) {
            const int4* rv = reinterpret_cast<const int4*>(row);
            const int nv = hidden_dim >> 4;
            if (use_sx) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int vi = lane;
                for (; vi + kWave < nv; vi += (kWave << 1)) {
                    const int4 q0 = rv[vi];
                    const int4 q1 = rv[vi + kWave];
                    const int s0 = vi << 2;
                    const int s1 = (vi + kWave) << 2;
                    const float4 x00 = sx4[s0 + 0];
                    const float4 x01 = sx4[s0 + 1];
                    const float4 x02 = sx4[s0 + 2];
                    const float4 x03 = sx4[s0 + 3];
                    const float4 x10 = sx4[s1 + 0];
                    const float4 x11 = sx4[s1 + 1];
                    const float4 x12 = sx4[s1 + 2];
                    const float4 x13 = sx4[s1 + 3];
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.x), x00, acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.y), x01, acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.z), x02, acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.w), x03, acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q1.x), x10, acc1);
                    DOT_I8X4_F4(static_cast<uint32_t>(q1.y), x11, acc1);
                    DOT_I8X4_F4(static_cast<uint32_t>(q1.z), x12, acc1);
                    DOT_I8X4_F4(static_cast<uint32_t>(q1.w), x13, acc1);
                }
                if (vi < nv) {
                    const int4 q0 = rv[vi];
                    const int s0 = vi << 2;
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.x), sx4[s0 + 0], acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.y), sx4[s0 + 1], acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.z), sx4[s0 + 2], acc0);
                    DOT_I8X4_F4(static_cast<uint32_t>(q0.w), sx4[s0 + 3], acc0);
                }
                acc = acc0 + acc1;
            } else if (x_vec16) {
                const uint4* xvp = reinterpret_cast<const uint4*>(x_f16);
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                int vi = lane;
                for (; vi + kWave < nv; vi += (kWave << 1)) {
                    const int4 q0 = rv[vi];
                    const int4 q1 = rv[vi + kWave];
                    const int xi0 = vi << 1;
                    const int xi1 = (vi + kWave) << 1;
                    const uint4 x00 = xvp[xi0 + 0];
                    const uint4 x01 = xvp[xi0 + 1];
                    const uint4 x10 = xvp[xi1 + 0];
                    const uint4 x11 = xvp[xi1 + 1];
                    DOT_I8X8_U4(static_cast<uint32_t>(q0.x), static_cast<uint32_t>(q0.y), x00, acc0);
                    DOT_I8X8_U4(static_cast<uint32_t>(q0.z), static_cast<uint32_t>(q0.w), x01, acc0);
                    DOT_I8X8_U4(static_cast<uint32_t>(q1.x), static_cast<uint32_t>(q1.y), x10, acc1);
                    DOT_I8X8_U4(static_cast<uint32_t>(q1.z), static_cast<uint32_t>(q1.w), x11, acc1);
                }
                if (vi < nv) {
                    const int4 q0 = rv[vi];
                    const int xi0 = vi << 1;
                    const uint4 x00 = xvp[xi0 + 0];
                    const uint4 x01 = xvp[xi0 + 1];
                    DOT_I8X8_U4(static_cast<uint32_t>(q0.x), static_cast<uint32_t>(q0.y), x00, acc0);
                    DOT_I8X8_U4(static_cast<uint32_t>(q0.z), static_cast<uint32_t>(q0.w), x01, acc0);
                }
                acc = acc0 + acc1;
            } else {
                for (int vi = lane; vi < nv; vi += kWave) {
                    const int4 q = rv[vi];
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                    const int bc = vi << 4;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc = fmaf(static_cast<float>(qb[j]), f16_to_f32(x_f16[bc + j]), acc);
                    }
                }
            }
        } else {
            for (int c = lane; c < hidden_dim; c += kWave) {
                acc = fmaf(
                    static_cast<float>(row[c]),
                    use_sx ? s_x[c] : f16_to_f32(x_f16[c]),
                    acc);
            }
        }
        const float dot = wave_sum_down(acc);
        const float logit = (lane == 0) ? (f16_to_f32(w_scale_f16[v]) * dot) : neg_inf();
        const int hit = __shfl(static_cast<int>(lane == 0 && better(logit, v, wv, wi)), 0, kWave);
        if (hit) {
            if (lane == 0) {
                s_wval[wid][wp] = logit;
                s_wid[wid][wp] = v;
            }
            asm volatile("" ::: "memory");
            float my_v = neg_inf();
            int32_t my_id = -1;
            int my_idx = -1;
            for (int i = lane; i < top_k; i += kWave) {
                const float cv = s_wval[wid][i];
                const int32_t cid = s_wid[wid][i];
                if (my_idx < 0 || better(my_v, my_id, cv, cid)) {
                    my_v = cv;
                    my_id = cid;
                    my_idx = i;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down(my_v, off, kWave);
                const int32_t oi = __shfl_down(my_id, off, kWave);
                const int oidx = __shfl_down(my_idx, off, kWave);
                if (oidx >= 0 && (my_idx < 0 || better(my_v, my_id, ov, oi))) {
                    my_v = ov;
                    my_id = oi;
                    my_idx = oidx;
                }
            }
            wp = __shfl(my_idx, 0, kWave);
            wv = __shfl(my_v, 0, kWave);
            wi = __shfl(my_id, 0, kWave);
        }
    }

    #undef DOT_I8X8_U4
    #undef DOT_I8X4_F4

    __syncthreads();

    // Parallel block top-k reduction across all 256 threads in LDS.
    // Emits the block's top-k candidates in descending order with exact tie-break
    // (smaller token ID wins).
    const int total_warp_cands = kLmWarps * top_k;
    const int base = blockIdx.x * top_k;
    for (int r = 0; r < top_k; ++r) {
        float bv = neg_inf();
        int32_t bi = -1;
        int bidx = -1;
        for (int idx = tid; idx < total_warp_cands; idx += kLmThreads) {
            const int w = idx / top_k;
            const int i = idx - w * top_k;
            const int32_t cid = s_wid[w][i];
            if (cid >= 0) {
                const float cv = s_wval[w][i];
                if (bidx < 0 || better(cv, cid, bv, bi)) {
                    bv = cv;
                    bi = cid;
                    bidx = idx;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, kWave);
            const int32_t oi = __shfl_down(bi, off, kWave);
            const int oidx = __shfl_down(bidx, off, kWave);
            if (oidx >= 0 && (bidx < 0 || better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
                bidx = oidx;
            }
        }
        if (lane == 0) {
            s_red_val[wid] = bv;
            s_red_id[wid] = bi;
            s_red_idx[wid] = bidx;
        }
        __syncthreads();

        if (wid == 0) {
            float gv = (lane < kLmWarps) ? s_red_val[lane] : neg_inf();
            int32_t gi = (lane < kLmWarps) ? s_red_id[lane] : -1;
            int gidx = (lane < kLmWarps) ? s_red_idx[lane] : -1;
            #pragma unroll
            for (int off = kLmWarps / 2; off > 0; off >>= 1) {
                const float ov = __shfl_down(gv, off, kWave);
                const int32_t oi = __shfl_down(gi, off, kWave);
                const int oidx = __shfl_down(gidx, off, kWave);
                if (oidx >= 0 && (gidx < 0 || better(ov, oi, gv, gi))) {
                    gv = ov;
                    gi = oi;
                    gidx = oidx;
                }
            }
            if (lane == 0) {
                cand_ids[base + r] = gi;
                cand_vals[base + r] = gv;
                if (gidx >= 0) {
                    const int w = gidx / top_k;
                    const int i = gidx - w * top_k;
                    s_wid[w][i] = -1;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(kLmThreads) void rdna4_lm_head_stage2_topk(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_logits,
    int total_cands, int top_k)
{
    __shared__ float s_red_val[kLmWarps];
    __shared__ int32_t s_red_id[kLmWarps];
    __shared__ float s_prev_val;
    __shared__ int32_t s_prev_id;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float prev_val = neg_inf();
    int32_t prev_id = -1;

    // Parallel block top-k selection across all 256 threads in LDS.
    // Stage 1 assigns each token ID to exactly one global warp, so valid
    // candidate IDs are unique; strict `better(prev, cand)` yields exact
    // descending order with smaller token ID winning ties.
    for (int r = 0; r < top_k; ++r) {
        float bv = neg_inf();
        int32_t bi = -1;
        for (int idx = tid; idx < total_cands; idx += kLmThreads) {
            const int32_t cid = cand_ids[idx];
            if (cid >= 0) {
                const float cv = cand_vals[idx];
                if ((r == 0 || better(prev_val, prev_id, cv, cid)) && better(cv, cid, bv, bi)) {
                    bv = cv;
                    bi = cid;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, kWave);
            const int32_t oi = __shfl_down(bi, off, kWave);
            if (better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_red_val[wid] = bv;
            s_red_id[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float gv = (lane < kLmWarps) ? s_red_val[lane] : neg_inf();
            int32_t gi = (lane < kLmWarps) ? s_red_id[lane] : -1;
            #pragma unroll
            for (int off = kLmWarps / 2; off > 0; off >>= 1) {
                const float ov = __shfl_down(gv, off, kWave);
                const int32_t oi = __shfl_down(gi, off, kWave);
                if (better(ov, oi, gv, gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                out_ids[r] = gi;
                out_logits[r] = gv;
                s_prev_val = gv;
                s_prev_id = gi;
            }
        }
        __syncthreads();
        prev_val = s_prev_val;
        prev_id = s_prev_id;
    }
}

extern "C" __global__ __launch_bounds__(kWave) void rdna4_dflash2_verify_tree_kernel(
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ parent_idx,
    const int32_t* __restrict__ target_argmax,
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs,
    const float* __restrict__ rand_u,
    int32_t* __restrict__ out_accepted_tokens,
    int32_t* __restrict__ out_accepted_len,
    int num_nodes, int greedy)
{
    __shared__ int32_t s_par[kMaxTreeNodes], s_ok[kMaxTreeNodes], s_reach[kMaxTreeNodes], s_dep[kMaxTreeNodes];
    const int i = threadIdx.x;
    if (i < num_nodes) {
        int32_t p = parent_idx[i];
        s_par[i] = p;
        if (i == 0) {
            s_ok[0] = 1;
        } else if (p < 0 || p >= num_nodes || p == i) {
            s_ok[i] = 0;
        } else if (greedy != 0) {
            s_ok[i] = (draft_tokens[i] == target_argmax[p]) ? 1 : 0;
        } else {
            s_ok[i] = (rand_u[i] <= fminf(1.0f, target_probs[i] / fmaxf(draft_probs[i], 1e-12f))) ? 1 : 0;
        }
    }
    __syncthreads();
    if (i < num_nodes) {
        int cur = i, dep = 0, reach = 1;
        for (int step = 0; step < num_nodes && cur != 0; ++step) {
            if (cur < 0 || cur >= num_nodes || !s_ok[cur]) {
                reach = 0;
                break;
            }
            int p = s_par[cur];
            if (p < 0 || p >= num_nodes || p == cur) {
                reach = 0;
                break;
            }
            cur = p;
            ++dep;
        }
        if (cur != 0) reach = 0;
        s_reach[i] = reach;
        s_dep[i] = reach ? dep : -1;
    }
    __syncthreads();
    if (i == 0) {
        int best = 0, bdep = 0;
        for (int n = 1; n < num_nodes; ++n) {
            if (s_reach[n] && s_dep[n] > bdep) {
                best = n;
                bdep = s_dep[n];
            }
        }
        int cur = best;
        for (int k = bdep - 1; k >= 0; --k) {
            out_accepted_tokens[k] = draft_tokens[cur];
            cur = s_par[cur];
        }
        out_accepted_tokens[bdep] = target_argmax[best];
        *out_accepted_len = bdep + 1;
    }
}

extern "C" __global__ __launch_bounds__(256) void rdna4_rope_fp64_kernel(
    float* __restrict__ qk,
    const int32_t* __restrict__ positions,
    int num_tokens, int num_heads, int head_dim,
    double rope_theta, double freq_scale)
{
    constexpr double TWO_PI_HI = 0x1.921fb54442d18p+2;
    constexpr double TWO_PI_LO = 0x1.1a62633145c07p-52;
    constexpr double INV_TWO_PI = 1.0 / 6.28318530717958647692;
    const int half_d = head_dim >> 1;
    const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * half_d;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const double inv_hd = 1.0 / static_cast<double>(head_dim);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = static_cast<int>(idx % half_d);
        int64_t tmp = idx / half_d;
        int h = static_cast<int>(tmp % num_heads);
        int t = static_cast<int>(tmp / num_heads);
        int64_t base = (static_cast<int64_t>(t) * num_heads + h) * head_dim;

        double inv_freq = 1.0 / pow(rope_theta, (2.0 * static_cast<double>(d)) * inv_hd);
        double angle = (static_cast<double>(positions[t]) * freq_scale) * inv_freq;
        double k = rint(angle * INV_TWO_PI);
        double r = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
        double c = cos(r);
        double s = sin(r);
        double x0 = static_cast<double>(qk[base + d]);
        double x1 = static_cast<double>(qk[base + d + half_d]);
        qk[base + d] = static_cast<float>(x0 * c - x1 * s);
        qk[base + d + half_d] = static_cast<float>(x0 * s + x1 * c);
    }
}

extern "C" __global__ __launch_bounds__(256) void rdna4_sandwich_rmsnorm_quant_i8(
    const float* __restrict__ x,
    float* __restrict__ residual,
    const float* __restrict__ w_post,
    const float* __restrict__ w_norm,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int rows,
    int hidden,
    float eps_post,
    float eps_norm)
{
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || hidden <= 0) return;

    __shared__ float s_red[8];
    __shared__ float s_gmax[2][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(hidden);
    const float* x_row = x + row_off;
    float* res_row = residual + row_off;
    int8_t* q_row = q_out + row_off;
    const int num_groups = (hidden + 127) >> 7;
    float* scales_row = scales_out + static_cast<size_t>(r) * static_cast<size_t>(num_groups);

    const bool use_vec4 = ((hidden & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(x_row) |
           reinterpret_cast<uintptr_t>(res_row) |
           reinterpret_cast<uintptr_t>(w_post) |
           reinterpret_cast<uintptr_t>(w_norm)) & 15u) == 0u);
    const int n4 = hidden >> 2;

    // Pass 1: sum_sq(x) for post-norm RMS.
    float sum_sq_x = 0.0f;
    if (use_vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            sum_sq_x = fma32(v.x, v.x, sum_sq_x);
            sum_sq_x = fma32(v.y, v.y, sum_sq_x);
            sum_sq_x = fma32(v.z, v.z, sum_sq_x);
            sum_sq_x = fma32(v.w, v.w, sum_sq_x);
        }
    } else {
        for (int i = tid; i < hidden; i += 256) {
            const float v = x_row[i];
            sum_sq_x = fma32(v, v, sum_sq_x);
        }
    }
    sum_sq_x = wave_sum_down(sum_sq_x);
    if (lane == 0) s_red[wid] = sum_sq_x;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down(v, off, kWave);
        }
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv_rms_post = rsqrtf(s_red[0] / static_cast<float>(hidden) + eps_post);

    // Pass 2: in-place h = residual + rmsnorm(x, w_post, eps_post) and sum_sq(h).
    float sum_sq_h = 0.0f;
    if (use_vec4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        float4* r4 = reinterpret_cast<float4*>(res_row);
        for (int i = tid; i < n4; i += 256) {
            const float4 xv = x4[i];
            const float4 wpv = wp4[i];
            float4 hv = r4[i];
            hv.x = fma32(xv.x * inv_rms_post, wpv.x, hv.x);
            hv.y = fma32(xv.y * inv_rms_post, wpv.y, hv.y);
            hv.z = fma32(xv.z * inv_rms_post, wpv.z, hv.z);
            hv.w = fma32(xv.w * inv_rms_post, wpv.w, hv.w);
            r4[i] = hv;
            sum_sq_h = fma32(hv.x, hv.x, sum_sq_h);
            sum_sq_h = fma32(hv.y, hv.y, sum_sq_h);
            sum_sq_h = fma32(hv.z, hv.z, sum_sq_h);
            sum_sq_h = fma32(hv.w, hv.w, sum_sq_h);
        }
    } else {
        for (int i = tid; i < hidden; i += 256) {
            const float hv = fma32(x_row[i] * inv_rms_post, w_post[i], res_row[i]);
            res_row[i] = hv;
            sum_sq_h = fma32(hv, hv, sum_sq_h);
        }
    }
    sum_sq_h = wave_sum_down(sum_sq_h);
    if (lane == 0) s_red[wid] = sum_sq_h;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down(v, off, kWave);
        }
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv_rms_norm = rsqrtf(s_red[0] / static_cast<float>(hidden) + eps_norm);

    // Pass 3: y = rmsnorm(h, w_norm, eps_norm) + per-128 symmetric int8 quant.
    // Two 128-thread halves process two 128-element groups concurrently (1 float/thread).
    const int half_id = tid >> 7;
    const int local_i = tid & 127;
    const int sub_wave = (tid >> 5) & 3;
    for (int g_base = 0; g_base < num_groups; g_base += 2) {
        const int g = g_base + half_id;
        const int c = (g << 7) + local_i;
        float y_val = 0.0f;
        if (g < num_groups && c < hidden) {
            y_val = (res_row[c] * inv_rms_norm) * w_norm[c];
        }
        float abs_y = fabsf(y_val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            abs_y = fmaxf(abs_y, __shfl_down(abs_y, off, kWave));
        }
        if (lane == 0) {
            s_gmax[half_id][sub_wave] = abs_y;
        }
        __syncthreads();
        const float max_abs = fmaxf(
            fmaxf(s_gmax[half_id][0], s_gmax[half_id][1]),
            fmaxf(s_gmax[half_id][2], s_gmax[half_id][3]));
        const float scale = max_abs / 127.0f;
        if (g < num_groups && local_i == 0) {
            scales_row[g] = scale;
        }
        if (g < num_groups && c < hidden) {
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            int q = static_cast<int>(roundf(y_val * inv_scale));
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            q_row[c] = static_cast<int8_t>(q);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void rdna4_swiglu_quant_i8(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int rows,
    int inter)
{
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows || inter <= 0) return;

    __shared__ float s_gmax[2][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int half_id = tid >> 7;
    const int local_i = tid & 127;
    const int sub_wave = (tid >> 5) & 3;
    const int lane = tid & 31;

    const int num_groups = (inter + 127) >> 7;
    const int g = (static_cast<int>(blockIdx.x) << 1) + half_id;
    const int c = (g << 7) + local_i;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(inter);

    float y_val = 0.0f;
    if (g < num_groups && c < inter) {
        const size_t idx = row_off + static_cast<size_t>(c);
        const float gv = gate[idx];
        const float uv = up[idx];
        const float sig = 1.0f / (1.0f + expf(-gv));
        y_val = (gv * sig) * uv;
    }

    float abs_y = fabsf(y_val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        abs_y = fmaxf(abs_y, __shfl_down(abs_y, off, kWave));
    }
    if (lane == 0) {
        s_gmax[half_id][sub_wave] = abs_y;
    }
    __syncthreads();

    const float max_abs = fmaxf(
        fmaxf(s_gmax[half_id][0], s_gmax[half_id][1]),
        fmaxf(s_gmax[half_id][2], s_gmax[half_id][3]));
    const float scale = max_abs / 127.0f;
    if (g < num_groups && local_i == 0) {
        scales_out[static_cast<size_t>(r) * static_cast<size_t>(num_groups) + g] = scale;
    }
    if (g < num_groups && c < inter) {
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int q = static_cast<int>(roundf(y_val * inv_scale));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        q_out[row_off + static_cast<size_t>(c)] = static_cast<int8_t>(q);
    }
}
