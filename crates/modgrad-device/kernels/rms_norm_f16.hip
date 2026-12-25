// Wave-adaptive FP16 RMSNorm kernel for AMD RDNA 3/4 (wave32, e.g. gfx1102/gfx1201)
// and CDNA (wave64) GPUs via HIP warpSize.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float wave_reduce_sum(float v) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, warpSize);
    }
    return v;
}

__global__ void modgrad_rmsnorm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    const __half* xr = x + static_cast<size_t>(row) * dim;
    __half* orow = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]);
        sum_sq += v * v;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        int nwaves = blockDim.x / warpSize;
        float total = (lane < nwaves) ? smem[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]) * inv_rms * __half2float(w[i]);
        orow[i] = __float2half(v);
    }
}

extern "C" int modgrad_rmsnorm_f16(
    const void* x,
    const void* w,
    void* out,
    int rows,
    int dim,
    float eps,
    hipStream_t stream
) {
    constexpr int BLOCK = 256;
    modgrad_rmsnorm_f16_kernel<<<rows, BLOCK, 0, stream>>>(
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(w),
        reinterpret_cast<__half*>(out),
        dim,
        eps
    );
    return static_cast<int>(hipGetLastError());
}
