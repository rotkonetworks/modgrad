# Shared-prefix scoring vs packed scoring (2026-10-17), E8 AGENT + IDENTITY-LIST

| run | packed | prefix reuse | answers |
|---|---|---|---|
| SmolLM2-360M f32, 8 worlds | 450 s | 510 s | identical tables |
| SmolLM3-3B bf16, 1 world | 313 s | 290 s | identical |

At ~50-token prefixes the per-candidate continuations parallelise worse than one packed
pass on the small model. `FrozenLm::score` now reuses only for model_dim ≥ 1536 or
prefixes ≥ 256 tokens; batching all continuations over one shared cache is the fix.
