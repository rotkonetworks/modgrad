// CPU<->GPU link: throughput (pinned and pageable) and round-trip latency of a
// per-token exchange (8 KB H2D, tiny kernel, 8 KB D2H, synchronous).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)
__global__ void touch(float* d, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] += 1.0f; }
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
int main() {
  size_t sizes[] = {8 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20};
  float* dev; CK(hipMalloc(&dev, 256 << 20));
  float* pinned; CK(hipHostMalloc(&pinned, 256 << 20));
  std::vector<float> pageable((256 << 20) / 4, 1.0f);
  for (size_t s : sizes) {
    int reps = s < (1 << 20) ? 2000 : (s < (64 << 20) ? 100 : 10);
    for (int kind = 0; kind < 2; kind++) {
      void* h = kind ? (void*)pageable.data() : (void*)pinned;
      CK(hipMemcpy(dev, h, s, hipMemcpyHostToDevice));
      auto t = clk::now();
      for (int r = 0; r < reps; r++) CK(hipMemcpy(dev, h, s, hipMemcpyHostToDevice));
      double h2d = secs(t) / reps;
      t = clk::now();
      for (int r = 0; r < reps; r++) CK(hipMemcpy(h, dev, s, hipMemcpyDeviceToHost));
      double d2h = secs(t) / reps;
      printf("%-8s %9zu B: H2D %8.2f GB/s (%7.1f us)  D2H %8.2f GB/s (%7.1f us)\n", kind ? "pageable" : "pinned", s,
             s / h2d / 1e9, h2d * 1e6, s / d2h / 1e9, d2h * 1e6);
    }
  }
  // Per-token round trip: 8 KB in, kernel, 8 KB out, synchronous.
  int n = 2048;
  for (int warm = 0; warm < 100; warm++) {
    CK(hipMemcpy(dev, pinned, n * 4, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(touch, dim3((n + 255) / 256), dim3(256), 0, 0, dev, n);
    CK(hipMemcpy(pinned, dev, n * 4, hipMemcpyDeviceToHost));
  }
  int reps = 5000;
  auto t = clk::now();
  for (int r = 0; r < reps; r++) {
    CK(hipMemcpy(dev, pinned, n * 4, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(touch, dim3((n + 255) / 256), dim3(256), 0, 0, dev, n);
    CK(hipMemcpy(pinned, dev, n * 4, hipMemcpyDeviceToHost));
  }
  double rt = secs(t) / reps;
  printf("per-token round trip (8 KB H2D + kernel + 8 KB D2H, pinned, sync): %.1f us -> max %.0f exchanges/s\n", rt * 1e6, 1.0 / rt);
  // Empty kernel launch + sync latency.
  t = clk::now();
  for (int r = 0; r < reps; r++) { hipLaunchKernelGGL(touch, dim3(1), dim3(32), 0, 0, dev, 1); CK(hipDeviceSynchronize()); }
  printf("kernel launch + sync: %.1f us\n", secs(t) / reps * 1e6);
  return 0;
}
