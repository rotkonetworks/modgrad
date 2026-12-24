# Building modgrad

The entire workspace builds cleanly on CPU out of the box with zero GPU toolkits
or external checkouts required. GPU backends (`cuda`, `rocm`, `kfd`) are opt-in.

## Default build (CPU)

```bash
cargo check --workspace
cargo build --release -p bot_controller
cargo run --release -p bot_controller
```

Core library crates (`modgrad-ctm`, `modgrad-autograd`, `modgrad-memory`,
`modgrad-training`, `modgrad-compute`, `modgrad-device`, `modgrad-persist`,
`modgrad-mouth`, `modgrad-wasm`) and `isis` all have `rocm` disabled by default.
`modgrad-mouth` provides an exact pure-CPU f32 gated cross-attention path by
default (gradchecked against finite differences in `cargo test -p modgrad-mouth --lib`).

## Optional GPU backends

### AMD ROCm (`--features rocm`)

Requires ROCm installed (`/opt/rocm`: `libamdhip64`, `libhipblas`).

```bash
cargo check -p modgrad-mouth --features rocm
cargo check -p modgrad-lm-memory-bench --features rocm --bin em0_felt_cmm
cargo run --release -p modgrad-lm-memory-bench --features rocm --bin em0_felt_cmm
```

ROCm-only smoke binaries (`blt_*_smoke`, `blt_generate`, `blt_lifecycle`,
`blt_train_*`, `multimodal_smoke`) declare `required-features = ["rocm"]` so they
are skipped cleanly on CPU-only builds.

### NVIDIA CUDA (`--features cuda`)

Uses `cudarc` with `fallback-dynamic-loading` — no `nvcc` required at build time.
The external `candle-kernels` path dependency has been removed so standalone
clones build cleanly.

```bash
cargo build --release --features cuda
```

### AMD KFD (`--features kfd`)

Pure-Rust FFI to `/dev/kfd` ioctls (gfx1102 / RDNA3 experimental path).

```bash
cargo build --release --features kfd
```

## Test invocations

```bash
# Core CPU unit tests (CTM/CMM, felt episodic memory, pure-CPU mouth gradcheck, WASM)
cargo test -p modgrad-ctm --lib -p modgrad-memory -p modgrad-mouth --lib -p modgrad-wasm --lib

# Full workspace type-check (CPU)
cargo check --workspace
```

Hardware-gated GPU tests skip cleanly when no matching device is present.
