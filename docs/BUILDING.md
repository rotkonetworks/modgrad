# Building modgrad

The entire workspace builds cleanly on CPU out of the box with zero GPU toolkits
or external checkouts required. GPU backends (`rocm`, `cuda`, `kfd`) are opt-in.

## Default build (CPU)

```bash
cargo check --workspace
cargo build --release -p bot_controller
cargo run --release -p bot_controller
```

Core library crates (`modgrad-ctm`, `modgrad-autograd`, `modgrad-memory`,
`modgrad-training`, `modgrad-compute`, `modgrad-device`, `modgrad-persist`,
`modgrad-mouth`, `modgrad-wasm`) and `isis` all have `rocm` disabled by default.
`modgrad-mouth` provides an exact pure-CPU `f32` gated cross-attention path by
default (gradchecked against finite differences in `cargo test -p modgrad-mouth --lib`).

## Optional GPU backends

### AMD ROCm — RDNA3 (`gfx1102`) & RDNA4 (`gfx1201`)

Requires ROCm installed (`/opt/rocm`: `libamdhip64`, `libhipblas`, `hipcc`).
Both **RDNA3** (`gfx1102`, e.g. Radeon RX 7600M XT) and **RDNA4** (`gfx1201`,
e.g. Radeon RX 9070 XT) are supported using portable Wave32 HIP + `hipblasSgemm`.

Pass the target architecture via `ROCM_ARCH`:

```bash
# RDNA3 (e.g. RX 7600M XT)
ROCM_ARCH=gfx1102 cargo build --release --features rocm -p qwen_chat --bin qwen25_mem_midtrain

# RDNA4 (e.g. RX 9070 XT)
ROCM_ARCH=gfx1201 cargo build --release --features rocm -p qwen_chat --bin qwen25_mem_midtrain
```

`crates/modgrad-device/build.rs` compiles:
- Static HIP kernel archive (`libmodgrad_kernels.a`) for all comma-separated
  architectures in `ROCM_ARCH` (default `gfx1102,gfx1201`).
- Standalone runtime-loaded `--genco` code objects embedded via `include_bytes!`
  and loaded with `hipModuleLoadData` (using the **first** arch in `ROCM_ARCH`):
  - `seq_ops.co` (`kernels/seq_ops.hip` → `backend/seq_hip.rs`): embedding gather,
    RMSNorm fwd/bwd, sequence RoPE fwd/bwd, SwiGLU fwd/bwd, causal GQA fwd/bwd,
    fused in-place cross-entropy, GPU argmax.
  - `quant_matvec.co` (`kernels/quant_matvec.hip` → `backend/quant_hip.rs`):
    quantized matvec kernels (`F32`/`BF16`/`Q8_0`/`Q3_K`..`Q6_K`/`IQ*`/`NVFP4`).
  - `sheaf.co` (`kernels/sheaf.hip` → `backend/sheaf_hip.rs`): sheaf-ADMM and
    graph ops.

Other ROCm examples:

```bash
cargo check -p modgrad-mouth --features rocm
cargo run --release -p modgrad-lm-memory-bench --features rocm --bin em0_felt_cmm
```

### NVIDIA CUDA (`--features cuda`)

Uses `cudarc` with `fallback-dynamic-loading` — no `nvcc` required at build time.

```bash
cargo build --release --features cuda
```

### AMD KFD (`--features kfd`)

Experimental pure-Rust FFI to `/dev/kfd` ioctls (`gfx1102` / RDNA3).

```bash
cargo build --release --features kfd
```

## Live telemetry (`app.modgrad.com`)

`modgrad_io::obs::ObsClient` supports both local `http://` (`TcpStream`) and
production `https://` (`ureq` with pure-Rust `rustls`, zero OpenSSL required).

Provision an unlisted dashboard project:

```bash
curl -sX POST https://app.modgrad.com/api/v1/projects \
  -H "Content-Type: application/json" \
  -d '{"name": "my-run"}'
```

Export the returned URL and token when running trainers:

```bash
export MODGRAD_URL=https://app.modgrad.com
export MODGRAD_TOKEN=obsp_...
```

## Test invocations

```bash
# Core CPU unit tests
cargo test -p modgrad-ctm --lib -p modgrad-memory -p modgrad-mouth --lib -p modgrad-transformer --lib -p modgrad-io --lib obs

# Full workspace type-check (CPU)
cargo check --workspace
```

Hardware-gated GPU tests skip cleanly when no matching device is present.
