// General-purpose device-resident sequence transformer kernels (f32).
//
// Compiled to a standalone code object (`hipcc --genco`) and loaded via
// `hipModuleLoadData` in `backend/seq_hip.rs`. Every launch runs on the
// null (default) stream so kernels chain stream-ordered with `hipblasSgemm`
// without intermediate host synchronization.

#include <hip/hip_runtime.h>
#include <math.h>

extern "C" {

// Gather embedding rows for token IDs [T]: out[r, c] = embed[clamp(ids[r], 0, V-1), c].
// Grid: (T), Block: (256).
__global__ void gather_embed_f32(
    const float* __restrict__ embed,
    const int* __restrict__ ids,
    float* __restrict__ out,
    int T,
    int D,
    int V)
{
    int r = blockIdx.x;
    if (r >= T) return;
    int tid = ids[r];
    if (tid < 0) tid = 0;
    if (tid >= V) tid = V - 1;
    const float* src = embed + (size_t)tid * (size_t)D;
    float* dst = out + (size_t)r * (size_t)D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// Add 1D bias [D] to every row of y [T, D] in place.
// Grid: ((T*D + 255) / 256), Block: (256).
__global__ void add_bias_rows_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int T,
    int D)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * (size_t)D;
    if (idx < total) {
        y[idx] += bias[idx % (size_t)D];
    }
}

// Elementwise out[i] = a[i] + b[i].
// Grid: ((n + 255) / 256), Block: (256).
__global__ void add_vec_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// Elementwise dst[i] += src[i].
// Grid: ((n + 255) / 256), Block: (256).
__global__ void add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// RMSNorm forward saving per-row inverse RMS for exact backward.
// Grid: (T), Block: (256).
__global__ void rms_norm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    float* __restrict__ inv_rms,
    int T,
    int D,
    float eps)
{
    int r = blockIdx.x;
    if (r >= T) return;
    const float* xr = x + (size_t)r * (size_t)D;
    float* yr = y + (size_t)r * (size_t)D;

    float partial = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = xr[c];
        partial += v * v;
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = partial;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sdata[threadIdx.x] += sdata[threadIdx.x + off];
        __syncthreads();
    }

    __shared__ float s_ir;
    if (threadIdx.x == 0) {
        float ir = rsqrtf(sdata[0] / (float)D + eps);
        inv_rms[r] = ir;
        s_ir = ir;
    }
    __syncthreads();
    float ir = s_ir;

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        yr[c] = xr[c] * ir * w[c];
    }
}

// RMSNorm backward dx using saved per-row inv_rms.
// Grid: (T), Block: (256).
__global__ void rms_norm_bwd_dx_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int T,
    int D)
{
    int r = blockIdx.x;
    if (r >= T) return;
    const float* xr = x + (size_t)r * (size_t)D;
    const float* dyr = dy + (size_t)r * (size_t)D;
    float* dxr = dx + (size_t)r * (size_t)D;

    float partial = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        partial += xr[c] * (dyr[c] * w[c]);
    }

    __shared__ float sdata[256];
    sdata[threadIdx.x] = partial;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sdata[threadIdx.x] += sdata[threadIdx.x + off];
        __syncthreads();
    }

    float ir = inv_rms[r];
    float coeff = sdata[0] * (ir * ir) / (float)D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float g = dyr[c] * w[c];
        dxr[c] = ir * (g - xr[c] * coeff);
    }
}

// Sequence NEOX RoPE in place on [T, n_heads, head_dim] using precomputed cos/sin [max_seq, half].
// Grid: ((T * n_heads * (head_dim/2) + 255) / 256), Block: (256).
__global__ void rope_seq_f32(
    float* __restrict__ data,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int T,
    int n_heads,
    int head_dim,
    int inverse)
{
    int half = head_dim >> 1;
    int per_pos = n_heads * half;
    int total = T * per_pos;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int pos = idx / per_pos;
    int rem = idx - pos * per_pos;
    int h = rem / half;
    int i = rem - h * half;

    float c = cos_tab[(size_t)pos * half + i];
    float s = sin_tab[(size_t)pos * half + i];
    size_t off = ((size_t)pos * n_heads + h) * head_dim + i;
    float x0 = data[off];
    float x1 = data[off + half];
    if (inverse == 0) {
        data[off]        = x0 * c - x1 * s;
        data[off + half] = x0 * s + x1 * c;
    } else {
        data[off]        = x0 * c + x1 * s;
        data[off + half] = -x0 * s + x1 * c;
    }
}

// SwiGLU forward: out[i] = silu(gate[i]) * up[i].
// Grid: ((n + 255) / 256), Block: (256).
__global__ void swiglu_fwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float s = g / (1.0f + expf(-g));
    out[i] = s * up[i];
}

// SwiGLU backward: writes d_gate and d_up given d_out, gate, up.
// Grid: ((n + 255) / 256), Block: (256).
__global__ void swiglu_bwd_f32(
    const float* __restrict__ d_out,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    float dy = d_out[i];
    d_up[i] = dy * silu;
    d_gate[i] = dy * up[i] * dsilu;
}

// Causal grouped-query attention forward, saving probs [nh, T, T].
// Grid: (T, nh), Block: (64). Requires hd <= 256.
__global__ void causal_gqa_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ ctx,
    float* __restrict__ probs,
    int T,
    int nh,
    int n_kv,
    int hd,
    float q_scale)
{
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= T || h >= nh) return;
    int tid = threadIdx.x;
    int gqa = nh / n_kv;
    int kvh = h / gqa;
    int md = nh * hd;
    int kvd = n_kv * hd;
    int q_off = h * hd;
    int kv_off = kvh * hd;

    __shared__ float sq[256];
    for (int d = tid; d < hd; d += 64) {
        sq[d] = q[(size_t)i * md + q_off + d];
    }
    __syncthreads();

    float* p_row = probs + ((size_t)h * T + i) * T;
    float local_max = -INFINITY;
    for (int j = tid; j < T; j += 64) {
        if (j <= i) {
            const float* ks = k + (size_t)j * kvd + kv_off;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += sq[d] * ks[d];
            float s = dot * q_scale;
            p_row[j] = s;
            if (s > local_max) local_max = s;
        } else {
            p_row[j] = 0.0f;
        }
    }

    __shared__ float sred[64];
    sred[tid] = local_max;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) {
            float other = sred[tid + off];
            if (other > sred[tid]) sred[tid] = other;
        }
        __syncthreads();
    }
    float row_max = sred[0];

    float local_sum = 0.0f;
    for (int j = tid; j <= i; j += 64) {
        float e = expf(p_row[j] - row_max);
        p_row[j] = e;
        local_sum += e;
    }
    sred[tid] = local_sum;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sred[tid] += sred[tid + off];
        __syncthreads();
    }
    float inv_s = 1.0f / fmaxf(sred[0], 1e-20f);
    for (int j = tid; j <= i; j += 64) {
        p_row[j] *= inv_s;
    }
    __syncthreads();

    float* out_s = ctx + (size_t)i * md + q_off;
    for (int d = tid; d < hd; d += 64) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            acc += p_row[j] * v[(size_t)j * kvd + kv_off + d];
        }
        out_s[d] = acc;
    }
}

// Causal GQA backward step 1: compute d_score buffer [nh, T, T] and dq [T, nh*hd].
// Grid: (T, nh), Block: (64). Requires hd <= 256.
__global__ void causal_gqa_bwd_dq_f32(
    const float* __restrict__ d_ctx,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ probs,
    float* __restrict__ dq,
    float* __restrict__ ds_buf,
    int T,
    int nh,
    int n_kv,
    int hd,
    float q_scale)
{
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= T || h >= nh) return;
    int tid = threadIdx.x;
    int gqa = nh / n_kv;
    int kvh = h / gqa;
    int md = nh * hd;
    int kvd = n_kv * hd;
    int q_off = h * hd;
    int kv_off = kvh * hd;

    __shared__ float sdc[256];
    for (int d = tid; d < hd; d += 64) {
        sdc[d] = d_ctx[(size_t)i * md + q_off + d];
    }
    __syncthreads();

    const float* p_row = probs + ((size_t)h * T + i) * T;
    float* ds_row = ds_buf + ((size_t)h * T + i) * T;
    float local_dot = 0.0f;
    for (int j = tid; j < T; j += 64) {
        if (j <= i) {
            const float* vs = v + (size_t)j * kvd + kv_off;
            float dp = 0.0f;
            for (int d = 0; d < hd; ++d) dp += sdc[d] * vs[d];
            ds_row[j] = dp;
            local_dot += p_row[j] * dp;
        } else {
            ds_row[j] = 0.0f;
        }
    }

    __shared__ float sred[64];
    sred[tid] = local_dot;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sred[tid] += sred[tid + off];
        __syncthreads();
    }
    float dot_p_dp = sred[0];

    for (int j = tid; j <= i; j += 64) {
        ds_row[j] = p_row[j] * (ds_row[j] - dot_p_dp) * q_scale;
    }
    __syncthreads();

    float* dqs = dq + (size_t)i * md + q_off;
    for (int d = tid; d < hd; d += 64) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            acc += ds_row[j] * k[(size_t)j * kvd + kv_off + d];
        }
        dqs[d] = acc;
    }
}

// Causal GQA backward step 2: compute dk, dv [T, n_kv*hd] without atomics.
// Grid: (T, n_kv), Block: (64).
__global__ void causal_gqa_bwd_dkv_f32(
    const float* __restrict__ d_ctx,
    const float* __restrict__ q,
    const float* __restrict__ probs,
    const float* __restrict__ ds_buf,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int T,
    int nh,
    int n_kv,
    int hd)
{
    int j = blockIdx.x;
    int kvh = blockIdx.y;
    if (j >= T || kvh >= n_kv) return;
    int tid = threadIdx.x;
    int gqa = nh / n_kv;
    int h0 = kvh * gqa;
    int h1 = h0 + gqa;
    int md = nh * hd;
    int kvd = n_kv * hd;
    int kv_off = kvh * hd;

    for (int d = tid; d < hd; d += 64) {
        float acc_k = 0.0f;
        float acc_v = 0.0f;
        for (int h = h0; h < h1; ++h) {
            int q_off = h * hd + d;
            size_t base_h = (size_t)h * T;
            for (int i = j; i < T; ++i) {
                size_t idx = (base_h + i) * T + j;
                acc_k += ds_buf[idx] * q[(size_t)i * md + q_off];
                acc_v += probs[idx] * d_ctx[(size_t)i * md + q_off];
            }
        }
        dk[(size_t)j * kvd + kv_off + d] = acc_k;
        dv[(size_t)j * kvd + kv_off + d] = acc_v;
    }
}

// Fused row-wise softmax cross-entropy loss (+ optional in-place gradient overwrite).
// Uses double accumulation for max/sum_exp to match CPU reference precision on large vocabs.
// Grid: (T), Block: (256).
__global__ void ce_loss_grad_f32(
    float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ row_losses,
    int T,
    int V,
    int loss_start,
    float inv_n,
    int write_grad)
{
    int pos = blockIdx.x;
    if (pos >= T) return;
    int tid = threadIdx.x;
    float* row = logits + (size_t)pos * (size_t)V;

    if (pos < loss_start || pos >= T - 1) {
        if (tid == 0) row_losses[pos] = 0.0f;
        if (write_grad != 0) {
            for (int c = tid; c < V; c += 256) row[c] = 0.0f;
        }
        return;
    }

    int tgt = targets[pos + 1];
    if (tgt < 0) tgt = 0;
    if (tgt >= V) tgt = V - 1;

    __shared__ double s_tgt_logit;
    if (tid == 0) s_tgt_logit = (double)row[tgt];

    double local_max = -INFINITY;
    for (int c = tid; c < V; c += 256) {
        double v = (double)row[c];
        if (v > local_max) local_max = v;
    }

    __shared__ double sdata[256];
    sdata[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            double other = sdata[tid + off];
            if (other > sdata[tid]) sdata[tid] = other;
        }
        __syncthreads();
    }
    double row_max = sdata[0];

    double local_sum = 0.0;
    for (int c = tid; c < V; c += 256) {
        local_sum += exp((double)row[c] - row_max);
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sdata[tid] += sdata[tid + off];
        __syncthreads();
    }
    double row_sum = fmax(sdata[0], 1e-30);
    if (tid == 0) {
        row_losses[pos] = (float)(row_max + log(row_sum) - s_tgt_logit);
    }

    if (write_grad != 0) {
        double inv_s = 1.0 / row_sum;
        double d_inv_n = (double)inv_n;
        for (int c = tid; c < V; c += 256) {
            double p = exp((double)row[c] - row_max) * inv_s;
            double y = (c == tgt) ? 1.0 : 0.0;
            row[c] = (float)((p - y) * d_inv_n);
        }
    }
}

// Single-row argmax over vocab logits [V].
// Grid: (1), Block: (256).
__global__ void argmax_row_f32(
    const float* __restrict__ row,
    int* __restrict__ out_idx,
    int V)
{
    int tid = threadIdx.x;
    float best_v = -INFINITY;
    int best_i = 0;
    for (int c = tid; c < V; c += 256) {
        float v = row[c];
        if (v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = si[0];
}

} // extern "C"
