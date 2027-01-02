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
    // Packed 2xf16 in LDS: halves s_x LDS footprint (8 KB for H=4096, 16 KB max).
    __align__(16) __shared__ uint32_t s_x[kMaxSharedX >> 1];
    __shared__ float s_wval[kLmWarps][kMaxTopK];
    __shared__ int32_t s_wid[kLmWarps][kMaxTopK];
    __shared__ float s_red_val[kLmWarps];
    __shared__ int32_t s_red_id[kLmWarps];
    __shared__ int32_t s_red_idx[kLmWarps];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const bool use_sx = (hidden_dim <= kMaxSharedX) && ((hidden_dim & 1) == 0);
    const bool x_vec16 = ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u) && ((hidden_dim & 7) == 0);
    if (use_sx) {
        if (x_vec16) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_f16);
            uint4* sxv = reinterpret_cast<uint4*>(s_x);
            const int nxv = hidden_dim >> 3;
            for (int vi = tid; vi < nxv; vi += kLmThreads) {
                sxv[vi] = xv[vi];
            }
        } else {
            const int n2 = hidden_dim >> 1;
            for (int i = tid; i < n2; i += kLmThreads) {
                const uint32_t lo = static_cast<uint32_t>(x_f16[(i << 1) + 0]);
                const uint32_t hi = static_cast<uint32_t>(x_f16[(i << 1) + 1]);
                s_x[i] = lo | (hi << 16);
            }
        }
    }
    for (int i = lane; i < top_k; i += kWave) {
        s_wval[wid][i] = neg_inf();
        s_wid[wid][i] = -1;
    }
    __syncthreads();

    #define DOT_I8X4_F4_SCALARS(word, x0, x1, x2, x3, acc_v)                                    \
        do {                                                                                    \
            const uint32_t _w = (word);                                                         \
            (acc_v) = fma32(static_cast<float>(static_cast<int8_t>(_w & 0xFFu)), (x0), acc_v);  \
            (acc_v) = fma32(static_cast<float>(static_cast<int8_t>((_w >> 8) & 0xFFu)), (x1), acc_v); \
            (acc_v) = fma32(static_cast<float>(static_cast<int8_t>((_w >> 16) & 0xFFu)), (x2), acc_v); \
            (acc_v) = fma32(static_cast<float>(static_cast<int8_t>(_w >> 24)), (x3), acc_v);    \
        } while (0)

    const bool vec16 = (((reinterpret_cast<uintptr_t>(w_q8)) & 15u) == 0u) && ((hidden_dim & 15) == 0);
    const int gwarp = blockIdx.x * kLmWarps + wid;
    const int twarps = gridDim.x * kLmWarps;
    const uint4* sxv = reinterpret_cast<const uint4*>(s_x);
    int wp = 0;
    float wv = neg_inf();
    int32_t wi = -1;

    auto update_warp_topk = [&](float logit, int32_t v) {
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
    };

    // Process 2 vocab rows per wave simultaneously to halve s_x LDS reads.
    for (int v0 = gwarp * 2; v0 < vocab_size; v0 += twarps * 2) {
        const int v1 = v0 + 1;
        const bool has_v1 = (v1 < vocab_size);
        const int8_t* row0 = w_q8 + static_cast<int64_t>(v0) * hidden_dim;
        const int8_t* row1 = has_v1 ? (w_q8 + static_cast<int64_t>(v1) * hidden_dim) : nullptr;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (vec16) {
            const int4* rv0 = reinterpret_cast<const int4*>(row0);
            const int4* rv1 = has_v1 ? reinterpret_cast<const int4*>(row1) : nullptr;
            const int nv = hidden_dim >> 4;
            if (use_sx || x_vec16) {
                const uint4* xsrc = use_sx ? sxv : reinterpret_cast<const uint4*>(x_f16);
                for (int vi = lane; vi < nv; vi += kWave) {
                    const int4 q0 = rv0[vi];
                    const int4 q1 = has_v1 ? rv1[vi] : make_int4(0, 0, 0, 0);
                    const uint4 xv0 = xsrc[(vi << 1) + 0];
                    const uint4 xv1 = xsrc[(vi << 1) + 1];

                    const float f0 = f16_to_f32(static_cast<uint16_t>(xv0.x & 0xFFFFu));
                    const float f1 = f16_to_f32(static_cast<uint16_t>(xv0.x >> 16));
                    const float f2 = f16_to_f32(static_cast<uint16_t>(xv0.y & 0xFFFFu));
                    const float f3 = f16_to_f32(static_cast<uint16_t>(xv0.y >> 16));
                    const float f4 = f16_to_f32(static_cast<uint16_t>(xv0.z & 0xFFFFu));
                    const float f5 = f16_to_f32(static_cast<uint16_t>(xv0.z >> 16));
                    const float f6 = f16_to_f32(static_cast<uint16_t>(xv0.w & 0xFFFFu));
                    const float f7 = f16_to_f32(static_cast<uint16_t>(xv0.w >> 16));
                    DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q0.x), f0, f1, f2, f3, acc0);
                    DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q0.y), f4, f5, f6, f7, acc0);
                    if (has_v1) {
                        DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q1.x), f0, f1, f2, f3, acc1);
                        DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q1.y), f4, f5, f6, f7, acc1);
                    }

                    const float g0 = f16_to_f32(static_cast<uint16_t>(xv1.x & 0xFFFFu));
                    const float g1 = f16_to_f32(static_cast<uint16_t>(xv1.x >> 16));
                    const float g2 = f16_to_f32(static_cast<uint16_t>(xv1.y & 0xFFFFu));
                    const float g3 = f16_to_f32(static_cast<uint16_t>(xv1.y >> 16));
                    const float g4 = f16_to_f32(static_cast<uint16_t>(xv1.z & 0xFFFFu));
                    const float g5 = f16_to_f32(static_cast<uint16_t>(xv1.z >> 16));
                    const float g6 = f16_to_f32(static_cast<uint16_t>(xv1.w & 0xFFFFu));
                    const float g7 = f16_to_f32(static_cast<uint16_t>(xv1.w >> 16));
                    DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q0.z), g0, g1, g2, g3, acc0);
                    DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q0.w), g4, g5, g6, g7, acc0);
                    if (has_v1) {
                        DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q1.z), g0, g1, g2, g3, acc1);
                        DOT_I8X4_F4_SCALARS(static_cast<uint32_t>(q1.w), g4, g5, g6, g7, acc1);
                    }
                }
            } else {
                for (int vi = lane; vi < nv; vi += kWave) {
                    const int4 q0 = rv0[vi];
                    const int4 q1 = has_v1 ? rv1[vi] : make_int4(0, 0, 0, 0);
                    const int8_t* qb0 = reinterpret_cast<const int8_t*>(&q0);
                    const int8_t* qb1 = reinterpret_cast<const int8_t*>(&q1);
                    const int bc = vi << 4;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float xf = f16_to_f32(x_f16[bc + j]);
                        acc0 = fma32(static_cast<float>(qb0[j]), xf, acc0);
                        if (has_v1) acc1 = fma32(static_cast<float>(qb1[j]), xf, acc1);
                    }
                }
            }
        } else {
            const uint16_t* sx16 = reinterpret_cast<const uint16_t*>(s_x);
            for (int c = lane; c < hidden_dim; c += kWave) {
                const float xf = f16_to_f32(use_sx ? sx16[c] : x_f16[c]);
                acc0 = fma32(static_cast<float>(row0[c]), xf, acc0);
                if (has_v1) acc1 = fma32(static_cast<float>(row1[c]), xf, acc1);
            }
        }
        const float dot0 = wave_sum_down(acc0);
        const float logit0 = (lane == 0) ? (f16_to_f32(w_scale_f16[v0]) * dot0) : neg_inf();
        update_warp_topk(logit0, v0);
        if (has_v1) {
            const float dot1 = wave_sum_down(acc1);
            const float logit1 = (lane == 0) ? (f16_to_f32(w_scale_f16[v1]) * dot1) : neg_inf();
            update_warp_topk(logit1, v1);
        }
    }

    #undef DOT_I8X4_F4_SCALARS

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
    const bool q_vec4 = ((hidden & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(q_row) & 3u) == 0u);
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

    // Pass 3: 1 Wave32 per 128-element group (4 floats/lane x 32 lanes),
    // pure __shfl_xor max_abs, ZERO __syncthreads(), packed uint32_t 4x int8 stores.
    const float4* r4 = reinterpret_cast<const float4*>(res_row);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm);
    uint32_t* q4 = reinterpret_cast<uint32_t*>(q_row);
    for (int g = wid; g < num_groups; g += 8) {
        const int c0 = (g << 7) + (lane << 2);
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        if (use_vec4 && c0 + 3 < hidden) {
            const float4 hv = r4[c0 >> 2];
            const float4 wv = wn4[c0 >> 2];
            y0 = (hv.x * inv_rms_norm) * wv.x;
            y1 = (hv.y * inv_rms_norm) * wv.y;
            y2 = (hv.z * inv_rms_norm) * wv.z;
            y3 = (hv.w * inv_rms_norm) * wv.w;
        } else {
            if (c0 + 0 < hidden) y0 = (res_row[c0 + 0] * inv_rms_norm) * w_norm[c0 + 0];
            if (c0 + 1 < hidden) y1 = (res_row[c0 + 1] * inv_rms_norm) * w_norm[c0 + 1];
            if (c0 + 2 < hidden) y2 = (res_row[c0 + 2] * inv_rms_norm) * w_norm[c0 + 2];
            if (c0 + 3 < hidden) y3 = (res_row[c0 + 3] * inv_rms_norm) * w_norm[c0 + 3];
        }

        float max_abs = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, kWave));
        }

        const float scale = max_abs / 127.0f;
        if (lane == 0) {
            scales_row[g] = scale;
        }
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        auto quant_i8 = [&](float yv) -> int8_t {
            int q = static_cast<int>(roundf(yv * inv_scale));
            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
            return static_cast<int8_t>(q);
        };
        if (q_vec4 && c0 + 3 < hidden) {
            const uint32_t b0 = static_cast<uint8_t>(quant_i8(y0));
            const uint32_t b1 = static_cast<uint8_t>(quant_i8(y1));
            const uint32_t b2 = static_cast<uint8_t>(quant_i8(y2));
            const uint32_t b3 = static_cast<uint8_t>(quant_i8(y3));
            q4[c0 >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        } else {
            if (c0 + 0 < hidden) q_row[c0 + 0] = quant_i8(y0);
            if (c0 + 1 < hidden) q_row[c0 + 1] = quant_i8(y1);
            if (c0 + 2 < hidden) q_row[c0 + 2] = quant_i8(y2);
            if (c0 + 3 < hidden) q_row[c0 + 3] = quant_i8(y3);
        }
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

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int num_groups = (inter + 127) >> 7;
    const int g = (static_cast<int>(blockIdx.x) << 3) + wid;
    if (g >= num_groups) return;

    const int c0 = (g << 7) + (lane << 2);
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(inter);
    const float* g_row = gate + row_off;
    const float* u_row = up + row_off;
    int8_t* q_row = q_out + row_off;

    const bool in_vec4 = ((inter & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(g_row) | reinterpret_cast<uintptr_t>(u_row)) & 15u) == 0u);
    const bool q_vec4 = ((inter & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(q_row) & 3u) == 0u);

    auto silu_mul = [](float gv, float uv) -> float {
        const float sig = 1.0f / (1.0f + expf(-gv));
        return (gv * sig) * uv;
    };

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (in_vec4 && c0 + 3 < inter) {
        const float4 gv = reinterpret_cast<const float4*>(g_row)[c0 >> 2];
        const float4 uv = reinterpret_cast<const float4*>(u_row)[c0 >> 2];
        y0 = silu_mul(gv.x, uv.x);
        y1 = silu_mul(gv.y, uv.y);
        y2 = silu_mul(gv.z, uv.z);
        y3 = silu_mul(gv.w, uv.w);
    } else {
        if (c0 + 0 < inter) y0 = silu_mul(g_row[c0 + 0], u_row[c0 + 0]);
        if (c0 + 1 < inter) y1 = silu_mul(g_row[c0 + 1], u_row[c0 + 1]);
        if (c0 + 2 < inter) y2 = silu_mul(g_row[c0 + 2], u_row[c0 + 2]);
        if (c0 + 3 < inter) y3 = silu_mul(g_row[c0 + 3], u_row[c0 + 3]);
    }

    float max_abs = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off, kWave));
    }

    const float scale = max_abs / 127.0f;
    if (lane == 0) {
        scales_out[static_cast<size_t>(r) * static_cast<size_t>(num_groups) + g] = scale;
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    auto quant_i8 = [&](float yv) -> int8_t {
        int q = static_cast<int>(roundf(yv * inv_scale));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return static_cast<int8_t>(q);
    };
    if (q_vec4 && c0 + 3 < inter) {
        const uint32_t b0 = static_cast<uint8_t>(quant_i8(y0));
        const uint32_t b1 = static_cast<uint8_t>(quant_i8(y1));
        const uint32_t b2 = static_cast<uint8_t>(quant_i8(y2));
        const uint32_t b3 = static_cast<uint8_t>(quant_i8(y3));
        reinterpret_cast<uint32_t*>(q_row)[c0 >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    } else {
        if (c0 + 0 < inter) q_row[c0 + 0] = quant_i8(y0);
        if (c0 + 1 < inter) q_row[c0 + 1] = quant_i8(y1);
        if (c0 + 2 < inter) q_row[c0 + 2] = quant_i8(y2);
        if (c0 + 3 < inter) q_row[c0 + 3] = quant_i8(y3);
    }
}

static __device__ __forceinline__ int32_t sdot4_i32(int32_t a, int32_t b, int32_t acc) {
#if defined(__AMDGCN_FEATURE_DOT1_INSTS__)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#elif defined(__AMDGCN_FEATURE_DOT8_INSTS__) || defined(__gfx1102__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1200__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const int32_t a0 = static_cast<int8_t>(a & 0xFF);
    const int32_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int32_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int32_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int32_t b0 = static_cast<int8_t>(b & 0xFF);
    const int32_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int32_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int32_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// Stateless Wave32 W8A8 DOT4 GEMV/small-M GEMM (per-128 symmetric int8 groups).
// Grid: ((N + 15) / 16, M), Block: 256 threads (8 waves, 2 output rows per wave).
extern "C" __global__ __launch_bounds__(256) void rdna4_w8a8_gemv_i8(
    const int8_t* __restrict__ w_q8,    // [N, K]
    const float* __restrict__ w_scales, // [N, K / 128]
    const int8_t* __restrict__ x_q8,    // [M, K]
    const float* __restrict__ x_scales, // [M, K / 128]
    float* __restrict__ y_out,          // [M, N]
    int M, int N, int K)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int m = static_cast<int>(blockIdx.y);
    const int n0 = (static_cast<int>(blockIdx.x) << 4) + (wid << 1);
    const int n1 = n0 + 1;
    if (m >= M || n0 >= N || K <= 0) return;
    const bool has_n1 = (n1 < N);

    const int num_groups = (K + 127) >> 7;
    const int8_t* w_row0 = w_q8 + static_cast<size_t>(n0) * static_cast<size_t>(K);
    const int8_t* w_row1 = has_n1 ? (w_q8 + static_cast<size_t>(n1) * static_cast<size_t>(K)) : nullptr;
    const float* ws0 = w_scales + static_cast<size_t>(n0) * static_cast<size_t>(num_groups);
    const float* ws1 = has_n1 ? (w_scales + static_cast<size_t>(n1) * static_cast<size_t>(num_groups)) : nullptr;
    const int8_t* x_row = x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float* xs = x_scales + static_cast<size_t>(m) * static_cast<size_t>(num_groups);

    const bool vec16 = ((K & 127) == 0) &&
        (((reinterpret_cast<uintptr_t>(w_row0) | reinterpret_cast<uintptr_t>(x_row)) & 15u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (vec16) {
        // 32 lanes x 16B (int4) = 512B = 4 groups of 128 elements per iteration.
        // Each 8-lane sub-group owns one 128-element group with exact int32 reduction.
        const int4* wv0 = reinterpret_cast<const int4*>(w_row0);
        const int4* wv1 = has_n1 ? reinterpret_cast<const int4*>(w_row1) : nullptr;
        const int4* xv = reinterpret_cast<const int4*>(x_row);
        const int sg = lane >> 3;
        const int so = lane & 7;
        for (int g_base = 0; g_base < num_groups; g_base += 4) {
            const int g = g_base + sg;
            int32_t idot0 = 0;
            int32_t idot1 = 0;
            if (g < num_groups) {
                const int idx = (g << 3) + so;
                const int4 x4 = xv[idx];
                const int4 a4 = wv0[idx];
                idot0 = sdot4_i32(a4.x, x4.x, idot0);
                idot0 = sdot4_i32(a4.y, x4.y, idot0);
                idot0 = sdot4_i32(a4.z, x4.z, idot0);
                idot0 = sdot4_i32(a4.w, x4.w, idot0);
                if (has_n1) {
                    const int4 b4 = wv1[idx];
                    idot1 = sdot4_i32(b4.x, x4.x, idot1);
                    idot1 = sdot4_i32(b4.y, x4.y, idot1);
                    idot1 = sdot4_i32(b4.z, x4.z, idot1);
                    idot1 = sdot4_i32(b4.w, x4.w, idot1);
                }
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                idot0 += __shfl_down(idot0, off, 8);
                idot1 += __shfl_down(idot1, off, 8);
            }
            if (so == 0 && g < num_groups) {
                const float xsg = xs[g];
                acc0 = fma32(static_cast<float>(idot0), ws0[g] * xsg, acc0);
                if (has_n1) {
                    acc1 = fma32(static_cast<float>(idot1), ws1[g] * xsg, acc1);
                }
            }
        }
        const float out0 = wave_sum_down(acc0);
        if (lane == 0) y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + n0] = out0;
        if (has_n1) {
            const float out1 = wave_sum_down(acc1);
            if (lane == 0) y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + n1] = out1;
        }
    } else {
        for (int g = 0; g < num_groups; ++g) {
            const int start = g << 7;
            const int end = (start + 128 < K) ? (start + 128) : K;
            int32_t idot0 = 0;
            int32_t idot1 = 0;
            for (int k = start + lane; k < end; k += kWave) {
                const int32_t xv_s = static_cast<int32_t>(x_row[k]);
                idot0 += static_cast<int32_t>(w_row0[k]) * xv_s;
                if (has_n1) idot1 += static_cast<int32_t>(w_row1[k]) * xv_s;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                idot0 += __shfl_down(idot0, off, kWave);
                idot1 += __shfl_down(idot1, off, kWave);
            }
            if (lane == 0) {
                const float xsg = xs[g];
                acc0 = fma32(static_cast<float>(idot0), ws0[g] * xsg, acc0);
                if (has_n1) {
                    acc1 = fma32(static_cast<float>(idot1), ws1[g] * xsg, acc1);
                }
            }
        }
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + n0] = acc0;
            if (has_n1) {
                y_out[static_cast<size_t>(m) * static_cast<size_t>(N) + n1] = acc1;
            }
        }
    }
}
