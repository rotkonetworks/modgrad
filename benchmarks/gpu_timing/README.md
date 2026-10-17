# E8 on SmolLM3-3B, one world (AGENT + IDENTITY-LIST), 2026-10-17

| forward GEMMs | wall time | answers |
|---|---|---|
| CPU (32 cores) | 302 s | world 0 identical |
| hipBLAS, weights uploaded per call (`E8_DEVICE_GEMM=1`) | 341 s | world 0 identical |

Per-call upload of f32 weights loses to the CPU (as feedback_cpu_gpu_bench_framing /
residency notes predicted): the GEMMs are small (short sequences; only m ≥ 64 go to
the device) and every call re-sends its weight over PCIe. A speedup needs resident
weights (`GptModelResident`) with the layer tap, mid-stack read and K/V capture hooks.
