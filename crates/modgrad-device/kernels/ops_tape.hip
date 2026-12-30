// VRAM-resident `modgrad_autograd::Ops` kernels (f32, stream-ordered on default stream).
//
// Compiled standalone via `hipcc --genco` into `ops_tape.co` and loaded once via
// `hipModuleLoadData` in `backend/ops_hip.rs`. All backward kernels accumulate (`+=`)
// directly into destination gradient buffers so callers never allocate temp buffers
// or issue separate add passes.
//
// Exact formulas match `crates/modgrad-autograd/src/{kernels.rs, ops.rs, tape.rs}`.

#include <hip/hip_runtime.h>
#include <math.h>

#define OT_BLOCK 256
#define OT_GC 0.7978845608028654f
#define OT_GA 0.044715f

__device__ __forceinline__ float ot_block_sum(float v) {
    __shared__ float sh[OT_BLOCK];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = OT_BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    float res = sh[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float ot_block_max(float v) {
    __shared__ float sh[OT_BLOCK];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = OT_BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    float res = sh[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float ot_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

extern "C" {

// ─────────────────────────── elementwise & broadcast ───────────────────────────

__global__ void ops_fill_f32(float* __restrict__ out, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = val;
}

__global__ void ops_add_fwd(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void ops_sub_fwd(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void ops_mul_fwd(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void ops_mul_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ da, float* __restrict__ db, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        da[i] += gi * b[i];
        db[i] += gi * a[i];
    }
}

__global__ void ops_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void ops_sub_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] -= src[i];
}

__global__ void ops_add_scaled_inplace(float* __restrict__ dst, const float* __restrict__ src, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += s * src[i];
}

__global__ void ops_scalar_mul_fwd(const float* __restrict__ a, float* __restrict__ out, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * s;
}

__global__ void ops_add_scalar_fwd(const float* __restrict__ a, float* __restrict__ out, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + s;
}

__global__ void ops_scale_by_fwd(const float* __restrict__ x, const float* __restrict__ s, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] * s[0];
}

__global__ void ops_scale_by_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, const float* __restrict__ s,
    float* __restrict__ dx, float* __restrict__ ds, int n)
{
    float sv = s[0];
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gi = g[i];
        dx[i] += gi * sv;
        local += gi * x[i];
    }
    float bsum = ot_block_sum(local);
    if (threadIdx.x == 0) atomicAdd(ds, bsum);
}

__global__ void ops_bias_add_fwd(
    const float* __restrict__ x, const float* __restrict__ b, float* __restrict__ out, int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) out[idx] = x[idx] + b[idx % cols];
}

__global__ void ops_col_sum_acc(const float* __restrict__ g, float* __restrict__ db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        float acc = 0.0f;
        for (int r = 0; r < rows; ++r) acc += g[(size_t)r * cols + c];
        db[c] += acc;
    }
}

__global__ void ops_mul_row_fwd(
    const float* __restrict__ x, const float* __restrict__ rv, float* __restrict__ out, int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) out[idx] = x[idx] * rv[idx % cols];
}

__global__ void ops_mul_row_bwd_dx_acc(
    const float* __restrict__ g, const float* __restrict__ rv, float* __restrict__ dx, int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) dx[idx] += g[idx] * rv[idx % cols];
}

__global__ void ops_mul_row_bwd_dr_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dr, int rows, int cols)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        float acc = 0.0f;
        for (int r = 0; r < rows; ++r) {
            size_t o = (size_t)r * cols + c;
            acc += g[o] * x[o];
        }
        dr[c] += acc;
    }
}

__global__ void ops_minimum_fwd(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i], bv = b[i];
        out[i] = (av <= bv) ? av : bv;
    }
}

__global__ void ops_minimum_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ da, float* __restrict__ db, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (a[i] <= b[i]) da[i] += g[i];
        else db[i] += g[i];
    }
}

__global__ void ops_clamp_fwd(
    const float* __restrict__ x, float* __restrict__ out, float lo, float hi, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fminf(fmaxf(x[i], lo), hi);
}

__global__ void ops_clamp_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx,
    float lo, float hi, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v >= lo && v <= hi) dx[i] += g[i];
    }
}

// ───────────────────────────── unary activations ──────────────────────────────

__global__ void ops_gelu_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + tanhf(OT_GC * (v + OT_GA * v * v * v)));
    }
}

__global__ void ops_gelu_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float t = tanhf(OT_GC * (v + OT_GA * v * v * v));
        float du = OT_GC * (1.0f + 3.0f * OT_GA * v * v);
        dx[i] += g[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du);
    }
}

__global__ void ops_relu_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(x[i], 0.0f);
}

__global__ void ops_relu_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] > 0.0f) dx[i] += g[i];
}

__global__ void ops_sigmoid_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ot_sigmoid(x[i]);
}

__global__ void ops_sigmoid_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ out, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float y = out[i];
        dx[i] += g[i] * y * (1.0f - y);
    }
}

__global__ void ops_softplus_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)));
    }
}

__global__ void ops_softplus_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[i] * ot_sigmoid(x[i]);
}

__global__ void ops_sqrt_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(x[i]);
}

__global__ void ops_sqrt_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ out, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[i] * 0.5f / out[i];
}

__global__ void ops_cos_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = cosf(x[i]);
}

__global__ void ops_cos_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] -= g[i] * sinf(x[i]);
}

__global__ void ops_sin_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sinf(x[i]);
}

__global__ void ops_sin_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += g[i] * cosf(x[i]);
}

__global__ void ops_ln_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = logf(fmaxf(x[i], 1e-12f));
}

__global__ void ops_ln_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v > 1e-12f) dx[i] += g[i] / v;
    }
}

__global__ void ops_recip_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / x[i];
}

__global__ void ops_recip_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ out, float* __restrict__ dx, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float y = out[i];
        dx[i] -= g[i] * y * y;
    }
}

__global__ void ops_exp_neg_clamp_fwd(
    const float* __restrict__ x, float* __restrict__ out, float lo, float hi, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = expf(-fminf(fmaxf(x[i], lo), hi));
}

__global__ void ops_exp_neg_clamp_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, const float* __restrict__ out,
    float* __restrict__ dx, float lo, float hi, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        if (v >= lo && v <= hi) dx[i] -= g[i] * out[i];
    }
}

// ──────────────────────────── reductions & norms ──────────────────────────────

__global__ void ops_sum_fwd(const float* __restrict__ x, float* __restrict__ out, int n) {
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        local += x[i];
    }
    float bsum = ot_block_sum(local);
    if (threadIdx.x == 0) atomicAdd(out, bsum);
}

__global__ void ops_sum_bwd_acc(const float* __restrict__ g, float* __restrict__ dx, int n) {
    float gv = g[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] += gv;
}

__global__ void ops_softmax_rows_fwd(
    const float* __restrict__ x, float* __restrict__ out, int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = out + (size_t)r * cols;
    float lm = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) lm = fmaxf(lm, xr[c]);
    float m = ot_block_max(lm);
    float ls = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(xr[c] - m);
        yr[c] = e;
        ls += e;
    }
    float inv = 1.0f / ot_block_sum(ls);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] *= inv;
}

__global__ void ops_softmax_rows_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ y, float* __restrict__ dx, int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* gr = g + (size_t)r * cols;
    const float* yr = y + (size_t)r * cols;
    float* dxr = dx + (size_t)r * cols;
    float ld = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ld += yr[c] * gr[c];
    float dot = ot_block_sum(ld);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dxr[c] += yr[c] * (gr[c] - dot);
}

__global__ void ops_log_softmax_rows_fwd(
    const float* __restrict__ x, float* __restrict__ out, int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * cols;
    float* yr = out + (size_t)r * cols;
    float lm = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) lm = fmaxf(lm, xr[c]);
    float m = ot_block_max(lm);
    float ls = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ls += expf(xr[c] - m);
    float lse = m + logf(ot_block_sum(ls));
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] - lse;
}

__global__ void ops_log_softmax_rows_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ y, float* __restrict__ dx, int rows, int cols)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* gr = g + (size_t)r * cols;
    const float* yr = y + (size_t)r * cols;
    float* dxr = dx + (size_t)r * cols;
    float ls = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) ls += gr[c];
    float gs = ot_block_sum(ls);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dxr[c] += gr[c] - expf(yr[c]) * gs;
}

__global__ void ops_layernorm_fwd(
    const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ bias,
    float* __restrict__ out, int rows, int d, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * d;
    float* yr = out + (size_t)r * d;
    float s = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) s += xr[c];
    float mean = ot_block_sum(s) / (float)d;
    float v = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = xr[c] - mean;
        v += diff * diff;
    }
    float inv = rsqrtf(ot_block_sum(v) / (float)d + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        yr[c] = (xr[c] - mean) * inv * scale[c] + bias[c];
    }
}

__global__ void ops_layernorm_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ dx, float* __restrict__ dscale, float* __restrict__ dbias,
    int rows, int d, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * d;
    const float* gr = g + (size_t)r * d;
    float* dxr = dx + (size_t)r * d;
    float s = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) s += xr[c];
    float mean = ot_block_sum(s) / (float)d;
    float v = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float diff = xr[c] - mean;
        v += diff * diff;
    }
    float inv = rsqrtf(ot_block_sum(v) / (float)d + eps);
    float s1 = 0.0f, s2 = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float xhat = (xr[c] - mean) * inv;
        float gs = gr[c] * scale[c];
        s1 += gs;
        s2 += gs * xhat;
        atomicAdd(&dscale[c], gr[c] * xhat);
        atomicAdd(&dbias[c], gr[c]);
    }
    float m1 = ot_block_sum(s1) / (float)d;
    float m2 = ot_block_sum(s2) / (float)d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float xhat = (xr[c] - mean) * inv;
        float gs = gr[c] * scale[c];
        dxr[c] += inv * (gs - m1 - xhat * m2);
    }
}

__global__ void ops_rmsnorm_fwd(
    const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ out, int rows, int d, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * d;
    float* yr = out + (size_t)r * d;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) sq += xr[c] * xr[c];
    float inv = rsqrtf(ot_block_sum(sq) / (float)d + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) yr[c] = xr[c] * inv * scale[c];
}

__global__ void ops_rmsnorm_bwd_acc(
    const float* __restrict__ g, const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ dx, float* __restrict__ dscale, int rows, int d, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * d;
    const float* gr = g + (size_t)r * d;
    float* dxr = dx + (size_t)r * d;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) sq += xr[c] * xr[c];
    float inv = rsqrtf(ot_block_sum(sq) / (float)d + eps);
    float ld = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        ld += gr[c] * scale[c] * xr[c];
        atomicAdd(&dscale[c], gr[c] * xr[c] * inv);
    }
    float coeff = (inv * inv * inv / (float)d) * ot_block_sum(ld);
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dxr[c] += inv * scale[c] * gr[c] - coeff * xr[c];
    }
}

// ───────────────────────────── grouped NLM ops ────────────────────────────────

__global__ void ops_grouped_linear_fwd(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out, int n, int g, int ki, int ko)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)n * g * ko;
    if (idx >= total) return;
    int o = idx % ko;
    int grp = (idx / ko) % g;
    int row = idx / ((long)g * ko);
    const float* wr = w + ((long)grp * ko + o) * ki;
    const float* xr = x + ((long)row * g + grp) * ki;
    float acc = b[grp * ko + o];
    for (int k = 0; k < ki; ++k) acc += wr[k] * xr[k];
    out[idx] = acc;
}

__global__ void ops_grouped_linear_bwd_dx_acc(
    const float* __restrict__ dy, const float* __restrict__ w,
    float* __restrict__ dx, int n, int g, int ki, int ko)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)n * g * ki;
    if (idx >= total) return;
    int k = idx % ki;
    int grp = (idx / ki) % g;
    int row = idx / ((long)g * ki);
    const float* dr = dy + ((long)row * g + grp) * ko;
    const float* wg = w + (long)grp * ko * ki + k;
    float acc = 0.0f;
    for (int o = 0; o < ko; ++o) acc += wg[(long)o * ki] * dr[o];
    dx[idx] += acc;
}

__global__ void ops_grouped_linear_bwd_dw_acc(
    const float* __restrict__ dy, const float* __restrict__ x,
    float* __restrict__ dw, int n, int g, int ki, int ko)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)g * ko * ki;
    if (idx >= total) return;
    int k = idx % ki;
    int o = (idx / ki) % ko;
    int grp = idx / ((long)ko * ki);
    float acc = 0.0f;
    for (int row = 0; row < n; ++row) {
        acc += dy[((long)row * g + grp) * ko + o] * x[((long)row * g + grp) * ki + k];
    }
    dw[idx] += acc;
}

__global__ void ops_grouped_linear_bwd_db_acc(
    const float* __restrict__ dy, float* __restrict__ db, int n, int g, int ko)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = g * ko;
    if (idx >= total) return;
    float acc = 0.0f;
    for (int row = 0; row < n; ++row) acc += dy[(long)row * total + idx];
    db[idx] += acc;
}

__global__ void ops_grouped_glu_fwd(
    const float* __restrict__ x, float* __restrict__ out, int n, int g, int h)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)n * g * h;
    if (idx >= total) return;
    int i = idx % h;
    int grp = (idx / h) % g;
    int row = idx / ((long)g * h);
    long base = ((long)row * g + grp) * (2 * h);
    out[idx] = x[base + i] * ot_sigmoid(x[base + h + i]);
}

__global__ void ops_grouped_glu_bwd_acc(
    const float* __restrict__ dy, const float* __restrict__ x,
    float* __restrict__ dx, int n, int g, int h)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)n * g * h;
    if (idx >= total) return;
    int i = idx % h;
    int grp = (idx / h) % g;
    int row = idx / ((long)g * h);
    long base = ((long)row * g + grp) * (2 * h);
    float v = x[base + i];
    float s = ot_sigmoid(x[base + h + i]);
    float d = dy[idx];
    dx[base + i] += d * s;
    dx[base + h + i] += d * v * s * (1.0f - s);
}

// ───────────────────────────── layout & indexing ──────────────────────────────

__global__ void ops_permute4_fwd(
    const float* __restrict__ x, float* __restrict__ out,
    int od0, int od1, int od2, int od3,
    int s0, int s1, int s2, int s3)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)od0 * od1 * od2 * od3;
    if (idx >= total) return;
    long t = idx;
    int i3 = t % od3; t /= od3;
    int i2 = t % od2; t /= od2;
    int i1 = t % od1;
    int i0 = t / od1;
    out[idx] = x[(long)i0 * s0 + (long)i1 * s1 + (long)i2 * s2 + (long)i3 * s3];
}

__global__ void ops_permute4_bwd_acc(
    const float* __restrict__ dy, float* __restrict__ dx,
    int od0, int od1, int od2, int od3,
    int s0, int s1, int s2, int s3)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)od0 * od1 * od2 * od3;
    if (idx >= total) return;
    long t = idx;
    int i3 = t % od3; t /= od3;
    int i2 = t % od2; t /= od2;
    int i1 = t % od1;
    int i0 = t / od1;
    dx[(long)i0 * s0 + (long)i1 * s1 + (long)i2 * s2 + (long)i3 * s3] += dy[idx];
}

__global__ void ops_gather_cols_fwd(
    const float* __restrict__ x, const int* __restrict__ idx_col,
    float* __restrict__ out, int rows, int in_cols, int p)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * p;
    if (idx >= total) return;
    int r = idx / p;
    int j = idx % p;
    out[idx] = x[(long)r * in_cols + idx_col[j]];
}

__global__ void ops_gather_cols_bwd_acc(
    const float* __restrict__ dy, const int* __restrict__ idx_col,
    float* __restrict__ dx, int rows, int in_cols, int p)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * p;
    if (idx >= total) return;
    int r = idx / p;
    int j = idx % p;
    atomicAdd(&dx[(long)r * in_cols + idx_col[j]], dy[idx]);
}

__global__ void ops_gather_rows_batched(
    const float* __restrict__ src, const int* __restrict__ idx_row,
    float* __restrict__ out, int planes, int src_rows, int sb, int cols)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)planes * sb * cols;
    if (idx >= total) return;
    int c = idx % cols;
    long t = idx / cols;
    int r = t % sb;
    int p = t / sb;
    out[idx] = src[((long)p * src_rows + idx_row[r]) * cols + c];
}

__global__ void ops_scatter_rows_batched(
    const float* __restrict__ src, const int* __restrict__ idx_row,
    float* __restrict__ dst, int planes, int src_rows, int dst_rows, int sb, int cols)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)planes * sb * cols;
    if (idx >= total) return;
    int c = idx % cols;
    long t = idx / cols;
    int r = t % sb;
    int p = t / sb;
    int sr = (src_rows == 1) ? 0 : r;
    dst[((long)p * dst_rows + idx_row[r]) * cols + c] =
        src[((long)p * src_rows + sr) * cols + c];
}

__global__ void ops_slice_cols_fwd(
    const float* __restrict__ x, float* __restrict__ out, int rows, int in_cols, int start, int len)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * len;
    if (idx >= total) return;
    int r = idx / len;
    int j = idx % len;
    out[idx] = x[(long)r * in_cols + start + j];
}

__global__ void ops_slice_cols_bwd_acc(
    const float* __restrict__ dy, float* __restrict__ dx, int rows, int in_cols, int start, int len)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * len;
    if (idx >= total) return;
    int r = idx / len;
    int j = idx % len;
    dx[(long)r * in_cols + start + j] += dy[idx];
}

__global__ void ops_hcat_fwd(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
    int rows, int ca, int cb)
{
    int w = ca + cb;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * w;
    if (idx >= total) return;
    int r = idx / w;
    int j = idx % w;
    out[idx] = (j < ca) ? a[(long)r * ca + j] : b[(long)r * cb + (j - ca)];
}

__global__ void ops_hcat_bwd_acc(
    const float* __restrict__ dy, float* __restrict__ da, float* __restrict__ db,
    int rows, int ca, int cb)
{
    int w = ca + cb;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * w;
    if (idx >= total) return;
    int r = idx / w;
    int j = idx % w;
    if (j < ca) da[(long)r * ca + j] += dy[idx];
    else db[(long)r * cb + (j - ca)] += dy[idx];
}

__global__ void ops_repeat_rows_fwd(
    const float* __restrict__ x, float* __restrict__ out, int rows, int cols, int times)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * times * cols;
    if (idx >= total) return;
    int j = idx % cols;
    int r = (idx / cols) / times;
    out[idx] = x[(long)r * cols + j];
}

__global__ void ops_repeat_rows_bwd_acc(
    const float* __restrict__ dy, float* __restrict__ dx, int rows, int cols, int times)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int j = idx % cols;
    float acc = 0.0f;
    long base = (long)r * times * cols + j;
    for (int t = 0; t < times; ++t) acc += dy[base + (long)t * cols];
    dx[idx] += acc;
}

} // extern "C"
