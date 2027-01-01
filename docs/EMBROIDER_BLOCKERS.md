# Embroider blockers

## K10 tests red (pre-existing, uncommitted K10 work — not K11)

`cargo test -p modgrad-embroider` fails in `tests/barycentric.rs`
(6 failed / 5 passed): atom counts come out halved (e.g. `left: 4, right: 8`,
`left: 2, right: 4`) and `stage_delegates_and_reports_errors` misses its
first-moment target. The failing files (`src/barycentric.rs`,
`tests/barycentric.rs`, the `lib.rs` export) were already uncommitted before
the K11 ticket started; nothing in K11 touches them. The K11 example
(`examples/vq_barycentric_init.rs`) runs on the existing
`barycentric_discretize` and its own `debug_assert` (exactly `n_codes` atoms
per dimension) passes in a debug build.

K11 therefore used no weights and needs no download: synthetic 16-D
Gaussian-mixture latents, per the K11 fallback in
`docs/EMBROIDER_ANYTHING_KERNELS.md`.
