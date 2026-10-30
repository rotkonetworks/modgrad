#!/usr/bin/env bash
# Build modgrad-c27-wasm (a trained C27 brain + its pointer chase in the
# browser; obs #view=chase live mode) as a single-threaded wasm module. Same
# recipe as modgrad.com's scripts/build-engine.sh and obs's
# scripts/build_obs_wasm.sh: stable wasm32, empty RUSTFLAGS to drop
# target-cpu=native, wasm-bindgen --target web, optional wasm-opt.
#   OUT_DIR=~/rotko/modgrad-obs-replay/obs/pkg scripts/build_c27_wasm.sh
# Output: $OUT_DIR/modgrad_c27_wasm{.js,.d.ts,_bg.wasm}. The wasm-bindgen CLI
# must match the locked wasm-bindgen crate (Cargo.lock: 0.2.129).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO/obs/pkg}"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"
export RUSTFLAGS=''
(cd "$REPO" && nice -n 19 cargo build -q -p modgrad-c27-wasm --release --target wasm32-unknown-unknown -j "${JOBS:-2}")
WASM_IN="$TARGET_DIR/wasm32-unknown-unknown/release/modgrad_c27_wasm.wasm"
[ -f "$WASM_IN" ] || { echo "error: expected wasm at $WASM_IN" >&2; exit 1; }
mkdir -p "$OUT_DIR"
wasm-bindgen --target web --out-dir "$OUT_DIR" --out-name modgrad_c27_wasm "$WASM_IN"
if command -v wasm-opt >/dev/null 2>&1; then wasm-opt -O3 "$OUT_DIR/modgrad_c27_wasm_bg.wasm" -o "$OUT_DIR/modgrad_c27_wasm_bg.wasm"; fi
ls -la "$OUT_DIR"/modgrad_c27_wasm*
