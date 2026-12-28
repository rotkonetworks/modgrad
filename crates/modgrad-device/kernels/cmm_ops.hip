// Fused CMM HIP kernels — SPEC-04 Phase 1.
//
// Minimal op set used by `Ctm<CmmMemory>` (see GLIMMER_ADVISOR_SPECS.md
// SPEC-04 step 1): `silu`, `layer_norm`, elementwise `add`/`sub`/`mul`
// and a resident `adamw_step`. All kernels are device-resident: inputs
// and outputs are hip-device pointers, no host round-trips.
//
// Compiled by `crates/modgrad-device/build.rs` via hipcc; the only
// Rust-visible symbols are the `launch_*` functions below, declared
// `extern "C"` and mirrored in `src/backend/rocm.rs` (`ffi`).

#include <hip/hip_runtime.h>

#define CMM_BLOCK 256

extern "C" {

// ---------------------------------------------------------------- silu

__global__ void silu_fwd_kernel(const float* __restrict__ x,
                                float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

__global__ void silu_bwd_kernel(const float* __restrict__ dy,
                                const float* __restrict__ x,
                                float* __restrict__ dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + expf(-x[i]));  // sigmoid(x)
        dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s));
    }
}

hipError_t launch_silu_fwd(const float* x, float* y, int n) {
    if (n <= 0) return hipErrorInvalidValue;
    silu_fwd_kernel<<<(n + CMM_BLOCK - 1) / CMM_BLOCK, CMM_BLOCK>>>(x, y, n);
    return hipGetLastError();
}

hipError_t launch_silu_bwd(const float* dy, const float* x, float* dx, int n) {
    if (n <= 0) return hipErrorInvalidValue;
    silu_bwd_kernel<<<(n + CMM_BLOCK - 1) / CMM_BLOCK, CMM_BLOCK>>>(dy, x, dx, n);
    return hipGetLastError();
}

// ------------------------------------------------------------- layernorm

// One block per row; 256 threads cooperatively reduce via shared memory.
// Supports hidden sizes above CMM_BLOCK by striding the reduction loop.
__device__ __forceinline__ float cmm_block_reduce_sum(float v) {
    __shared__ float sh[CMM_BLOCK];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int stride = CMM_BLOCK / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
        __syncthreads();
    }
    return sh[0];
}

__global__ void layernorm_fwd_kernel(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     const float* __restrict__ beta,
                                     float* __restrict__ y,
                                     float* __restrict__ mean_out,
                                     float* __restrict__ rstd_out,
                                     int hidden, float eps) {
    int row = blockIdx.x;
    const float* x_row = x + (size_t)row * hidden;
    float* y_row = y + (size_t)row * hidden;
    float sum = 0.0f, sq = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float v = x_row[c];
        sum += v;
        sq += v * v;
    }
    float total = cmm_block_reduce_sum(sum);
    float total_sq = cmm_block_reduce_sum(sq);
    float inv_n = 1.0f / (float)hidden;
    float mean = total * inv_n;
    float var = fmaxf(total_sq * inv_n - mean * mean, 0.0f);
    float rstd = rsqrtf(var + eps);
    if (threadIdx.x == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        y_row[c] = (x_row[c] - mean) * rstd * gamma[c] + beta[c];
    }
}

__global__ void layernorm_bwd_kernel(const float* __restrict__ dy,
                                     const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     const float* __restrict__ mean_in,
                                     const float* __restrict__ rstd_in,
                                     float* __restrict__ dx,
                                     float* __restrict__ dgamma,
                                     float* __restrict__ dbeta,
                                     int hidden) {
    int row = blockIdx.x;
    const float* x_row = x + (size_t)row * hidden;
    const float* dy_row = dy + (size_t)row * hidden;
    float* dx_row = dx + (size_t)row * hidden;
    float mean = mean_in[row];
    float rstd = rstd_in[row];
    float sum_dyhat = 0.0f, sum_dyhat_xhat = 0.0f;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float dyhat = dy_row[c] * gamma[c];
        float xhat = (x_row[c] - mean) * rstd;
        sum_dyhat += dyhat;
        sum_dyhat_xhat += dyhat * xhat;
    }
    float mean_dyhat = cmm_block_reduce_sum(sum_dyhat) / (float)hidden;
    float mean_dyhat_xhat = cmm_block_reduce_sum(sum_dyhat_xhat) / (float)hidden;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float dyhat = dy_row[c] * gamma[c];
        float xhat = (x_row[c] - mean) * rstd;
        dx_row[c] = rstd * (dyhat - mean_dyhat - xhat * mean_dyhat_xhat);
        atomicAdd(&dgamma[c], dy_row[c] * xhat);
        atomicAdd(&dbeta[c], dy_row[c]);
    }
}

hipError_t launch_layernorm_fwd(const float* x, const float* gamma,
                                const float* beta, float* y,
                                float* mean_out, float* rstd_out,
                                int n, int hidden, float eps) {
    if (n <= 0 || hidden <= 0) return hipErrorInvalidValue;
    layernorm_fwd_kernel<<<n, CMM_BLOCK>>>(x, gamma, beta, y, mean_out,
                                           rstd_out, hidden, eps);
    return hipGetLastError();
}

hipError_t launch_layernorm_bwd(const float* dy, const float* x,
                                const float* gamma, const float* mean_in,
                                const float* rstd_in, float* dx,
                                float* dgamma, float* dbeta,
                                int n, int hidden) {
    if (n <= 0 || hidden <= 0) return hipErrorInvalidValue;
    hipError_t err = hipMemset(dgamma, 0, (size_t)hidden * sizeof(float));
    if (err != hipSuccess) return err;
    err = hipMemset(dbeta, 0, (size_t)hidden * sizeof(float));
    if (err != hipSuccess) return err;
    layernorm_bwd_kernel<<<n, CMM_BLOCK>>>(dy, x, gamma, mean_in, rstd_in,
                                           dx, dgamma, dbeta, hidden);
    return hipGetLastError();
}

// ----------------------------------------------------------- elementwise

// mode: 0 = add, 1 = sub, 2 = mul
__global__ void elementwise_op_kernel(const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      float* __restrict__ out,
                                      int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i], bv = b[i];
        out[i] = (mode == 0) ? av + bv : (mode == 1) ? av - bv : av * bv;
    }
}

hipError_t launch_elementwise_op(const float* a, const float* b,
                                 float* out, int n, int mode) {
    if (n <= 0 || mode < 0 || mode > 2) return hipErrorInvalidValue;
    elementwise_op_kernel<<<(n + CMM_BLOCK - 1) / CMM_BLOCK, CMM_BLOCK>>>(
        a, b, out, n, mode);
    return hipGetLastError();
}

// ---------------------------------------------------------- adamw_resident

// In-place p, m, v update in VRAM. Bias corrections are computed once
// on the host and passed in; `t` is the 1-based step count.
__global__ void adamw_step_kernel(float* __restrict__ p,
                                  float* __restrict__ m,
                                  float* __restrict__ v,
                                  const float* __restrict__ g,
                                  int n, float lr, float beta1,
                                  float beta2, float eps, float wd,
                                  float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * gi;
        v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        float mhat = m[i] / bc1;
        float vhat = v[i] / bc2;
        p[i] -= lr * wd * p[i] + lr * mhat / (sqrtf(vhat) + eps);
    }
}

hipError_t launch_adamw_step_resident(float* p, float* m, float* v,
                                      const float* g, int n, float lr,
                                      float beta1, float beta2, float eps,
                                      float wd, int t) {
    if (n <= 0 || t <= 0) return hipErrorInvalidValue;
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    adamw_step_kernel<<<(n + CMM_BLOCK - 1) / CMM_BLOCK, CMM_BLOCK>>>(
        p, m, v, g, n, lr, beta1, beta2, eps, wd, bc1, bc2);
    return hipGetLastError();
}

} // extern "C"
