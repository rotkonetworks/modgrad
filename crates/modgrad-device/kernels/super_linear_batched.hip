// Batched per-neuron linear (CTM neuron-level MLP) — custom hipcc kernels.
//
// Layout (row-major): x / trace [B × N × I], out / d_out [B × N × O],
// weights [N × O × I], bias [N × O]. One launch covers the whole batch
// (the typed ROCm path used to launch one kernel per example).
//
//   fwd:    out[b,n,i]  = bias[n,i] + Σ_k W[n,i,k] · x[b,n,k]
//   bwd_dx: dx[b,n,k]   = Σ_i W[n,i,k] · d[b,n,i]          (overwrite)
//   bwd_dw: dW[n,i,k]  += Σ_b d[b,n,i] · x[b,n,k]          (accumulate)
#include <hip/hip_runtime.h>

#define SLB_BLOCK 256

extern "C" {

__global__ void slb_fwd_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               const float* __restrict__ bias, float* __restrict__ out,
                               int B, int N, int I, int O) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * N * O;
    if (idx >= total) return;
    int i = idx % O;
    int n = (idx / O) % N;
    int b = idx / ((long)N * O);
    const float* row = w + ((long)n * O + i) * I;
    const float* t = x + ((long)b * N + n) * I;
    float acc = bias[n * O + i];
    for (int k = 0; k < I; ++k) acc += row[k] * t[k];
    out[idx] = acc;
}

__global__ void slb_bwd_dx_kernel(const float* __restrict__ d, const float* __restrict__ w,
                                  float* __restrict__ dx, int B, int N, int I, int O) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * N * I;
    if (idx >= total) return;
    int k = idx % I;
    int n = (idx / I) % N;
    int b = idx / ((long)N * I);
    const float* dd = d + ((long)b * N + n) * O;
    const float* wn = w + (long)n * O * I + k;
    float acc = 0.0f;
    for (int i = 0; i < O; ++i) acc += wn[(long)i * I] * dd[i];
    dx[idx] = acc;
}

__global__ void slb_bwd_dw_kernel(const float* __restrict__ d, const float* __restrict__ x,
                                  float* __restrict__ dw, int B, int N, int I, int O) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * O * I;
    if (idx >= total) return;
    int k = idx % I;
    int i = (idx / I) % O;
    int n = idx / ((long)O * I);
    float acc = 0.0f;
    for (int b = 0; b < B; ++b)
        acc += d[((long)b * N + n) * O + i] * x[((long)b * N + n) * I + k];
    dw[idx] += acc;
}

static int slb_blocks(long total) { return (int)((total + SLB_BLOCK - 1) / SLB_BLOCK); }

hipError_t launch_super_linear_fwd_batched(const float* x, const float* w, const float* bias,
                                           float* out, int B, int N, int I, int O) {
    if (B <= 0 || N <= 0 || I <= 0 || O <= 0) return hipErrorInvalidValue;
    slb_fwd_kernel<<<slb_blocks((long)B * N * O), SLB_BLOCK, 0, 0>>>(x, w, bias, out, B, N, I, O);
    return hipGetLastError();
}

hipError_t launch_super_linear_bwd_dx_batched(const float* d, const float* w, float* dx,
                                              int B, int N, int I, int O) {
    if (B <= 0 || N <= 0 || I <= 0 || O <= 0) return hipErrorInvalidValue;
    slb_bwd_dx_kernel<<<slb_blocks((long)B * N * I), SLB_BLOCK, 0, 0>>>(d, w, dx, B, N, I, O);
    return hipGetLastError();
}

hipError_t launch_super_linear_bwd_dw_batched(const float* d, const float* x, float* dw,
                                              int B, int N, int I, int O) {
    if (B <= 0 || N <= 0 || I <= 0 || O <= 0) return hipErrorInvalidValue;
    slb_bwd_dw_kernel<<<slb_blocks((long)N * O * I), SLB_BLOCK, 0, 0>>>(d, x, dw, B, N, I, O);
    return hipGetLastError();
}

} // extern "C"
