# bf16 weight storage vs f32 (2026-10-17), E8 AGENT + IDENTITY-LIST

| run | f32 | bf16 | answers |
|---|---|---|---|
| SmolLM2-360M, 8 worlds | 450 s | 510 s | identical tables |
| SmolLM3-3B, 1 world | 383 s | 313 s | identical |

Peak RSS is unchanged (2.35 GB / 18.3 GB): the loader still builds the f32 copy and
converts after; loading straight to bf16 is the follow-up. CPU widening costs ~13% at
360M; at 3B halving the weight bytes wins (memory-bandwidth bound).
