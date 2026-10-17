# Frozen weights resident on the 7600M (2026-10-18), E8 AGENT + IDENTITY-LIST, quiet machine

| run | CPU | GPU (resident weights, matmuls on device; attention/norms on host) | answers |
|---|---|---|---|
| SmolLM2-360M f32, 8 worlds | 470 s | 338 s (1.4×) | identical tables |
| SmolLM3-3B bf16, 1 world | 266 s | 76 s (3.5×) | one AGENT When answer flips (bf16 activations on device); ORACLE-1 and IDENTITY-LIST identical |

The 360M speedup is bounded by host-side attention / norms; at 3B the matmuls dominate.
(The 18 GB "max RSS" of the 360M GPU line is RUSAGE_CHILDREN carrying the earlier 3B runs' peak.)
