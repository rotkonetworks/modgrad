//! Build-script helpers for the `modgrad-device` backends.
//!
//! When the `rocm` feature is enabled, we need the linker to find
//! `libamdhip64.so` and `libhipblas.so`. They live under
//! `/opt/rocm/lib` on every ROCm install (Ubuntu/Debian packages,
//! the upstream tarball, and the `rocm-*` rpms all use that path).
//! The bare `#[link(name = "amdhip64")]` attributes in
//! `src/backend/rocm.rs` rely on the linker's default search order,
//! which does NOT include `/opt/rocm/lib`. So without this script
//! the build fails with `unable to find library -lamdhip64`, which
//! is the issue session 2026-04-21 hit until the env var
//! `RUSTFLAGS="-L /opt/rocm/lib"` was set.
//!
//! This script does the equivalent at build time with zero caller
//! setup — `cargo build -p mazes --features rocm` just works.
//!
//! The `ROCM_PATH` environment variable (honored by hip and rocm
//! upstream) overrides the default `/opt/rocm` location for users
//! with a non-standard install (e.g. a project-local ROCm build).
//!
//! Custom hipcc kernels: when the `rocm` feature is on AND
//! `/opt/rocm/bin/hipcc` is present, this script compiles
//! `kernels/rms_norm.hip` to a host-side .o and links it into the
//! final binary. The Rust side gates the FFI declaration and the
//! corresponding dispatch arm on a custom cfg
//! (`modgrad_hipcc_kernels`) we set here, so hosts without hipcc
//! still pass `cargo check` cleanly — they just don't get the
//! RmsNormResident path (returns `Unsupported`).

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_ARCH");
    println!("cargo:rerun-if-changed=kernels/rms_norm.hip");
    println!("cargo:rerun-if-changed=kernels/rms_norm_f16.hip");
    println!("cargo:rerun-if-changed=kernels/super_linear_batched.hip");
    println!("cargo:rerun-if-changed=kernels/dequant_q4k.hip");
    println!("cargo:rerun-if-changed=kernels/matvec_q4k.hip");
    println!("cargo:rerun-if-changed=kernels/matvec_q5k.hip");
    println!("cargo:rerun-if-changed=kernels/matvec_q4k_dp4a.hip");
    println!("cargo:rerun-if-changed=kernels/matvec_q6k.hip");
    println!("cargo:rerun-if-changed=kernels/matvec_q6k_dp4a.hip");
    println!("cargo:rerun-if-changed=kernels/transformer_ops.hip");
    println!("cargo:rerun-if-changed=kernels/cmm_ops.hip");
    println!("cargo:rerun-if-changed=kernels/sdpa_decode.hip");
    println!("cargo:rerun-if-changed=kernels/sdpa_decode_flash.hip");
    println!("cargo:rerun-if-changed=kernels/per_neuron_glu_batched.hip");
    println!("cargo:rerun-if-changed=kernels/rope_backward.hip");
    println!("cargo:rerun-if-changed=kernels/sheaf.hip");
    println!("cargo:rerun-if-changed=kernels/quant_matvec.hip");
    println!("cargo:rerun-if-changed=kernels/seq_ops.hip");
    println!("cargo:rerun-if-changed=kernels/ops_tape.hip");
    println!("cargo:rerun-if-changed=kernels/rdna4_glimmer.hip");

    // Declare the custom cfg so rustc (1.80+ checking) doesn't warn.
    println!("cargo:rustc-check-cfg=cfg(modgrad_hipcc_kernels)");
    println!("cargo:rustc-check-cfg=cfg(modgrad_sheaf_co)");
    println!("cargo:rustc-check-cfg=cfg(modgrad_quant_co)");
    println!("cargo:rustc-check-cfg=cfg(modgrad_seq_co)");
    println!("cargo:rustc-check-cfg=cfg(modgrad_ops_co)");
    println!("cargo:rustc-check-cfg=cfg(modgrad_rdna4_co)");

    if std::env::var("CARGO_FEATURE_ROCM").is_ok() {
        let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
        println!("cargo:rustc-link-search=native={rocm}/lib");
        // Runtime RPATH so `cargo run` and the installed binary can
        // find the libs without needing LD_LIBRARY_PATH. If the user
        // prefers to avoid baked-in RPATH they can set
        // MODGRAD_NO_RPATH=1 in their environment.
        if std::env::var("MODGRAD_NO_RPATH").is_err() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm}/lib");
        }

        // Best-effort hipcc kernel compilation. Failure here is NOT a
        // build error — hosts without hipcc (or with mismatched ROCm)
        // still need `cargo check` to succeed, and the only feature
        // they lose is the resident dispatches that depend on the
        // missing kernel (which gracefully surface as
        // `BackendError::Unsupported`). We log the reason via
        // `cargo:warning=` so anyone *expecting* the kernels to
        // build sees why they didn't.
        compile_sheaf_code_object(&rocm);
        compile_quant_code_object(&rocm);
        compile_seq_code_object(&rocm);
        compile_ops_code_object(&rocm);
        compile_rdna4_code_object(&rocm);
        compile_hipcc_kernels(&rocm);
    }
}

/// Compile `kernels/sheaf.hip` to a standalone code object (`--genco`) that
/// `backend/sheaf_hip.rs` embeds and loads at runtime via `hipModuleLoadData`.
/// Kept OUT of the static kernel archive on purpose: linking many hipcc
/// objects into one archive has been seen to drop a kernel's fatbin
/// registration (adamw.hip, ROCm 7.2.4/gfx1102); runtime module loading has no
/// registration step at all. Sets `cfg(modgrad_sheaf_co)` on success.
fn compile_sheaf_code_object(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "kernels/sheaf.hip";
    if !Path::new(&hipcc).exists() || !Path::new(src).exists() {
        println!("cargo:warning=modgrad-device: hipcc or {src} missing; sheaf kernels unavailable.");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    let co = format!("{out_dir}/sheaf.co");
    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1102".to_string());
    let first_arch = arch_env
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("gfx1102");
    let sheaf_arch_arg = format!("--offload-arch={first_arch}");
    let status = Command::new(&hipcc)
        .args(["--genco", sheaf_arch_arg.as_str(), "-O3", src, "-o", &co])
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-cfg=modgrad_sheaf_co"),
        Ok(s) => println!("cargo:warning=modgrad-device: hipcc --genco {src} exited {s}; sheaf kernels unavailable."),
        Err(e) => println!("cargo:warning=modgrad-device: hipcc --genco {src} failed ({e}); sheaf kernels unavailable."),
    }
}

/// Compile `kernels/quant_matvec.hip` to a standalone code object (`--genco`)
/// loaded at runtime via `hipModuleLoadData` in `backend/quant_hip.rs`.
fn compile_quant_code_object(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "kernels/quant_matvec.hip";
    if !Path::new(&hipcc).exists() || !Path::new(src).exists() {
        println!("cargo:warning=modgrad-device: hipcc or {src} missing; quant_hip kernels unavailable.");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    let co = format!("{out_dir}/quant_matvec.co");
    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let first_arch = arch_env
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("gfx1201");
    let arch_arg = format!("--offload-arch={first_arch}");
    let status = Command::new(&hipcc)
        .args(["--genco", arch_arg.as_str(), "-O3", src, "-o", &co])
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-cfg=modgrad_quant_co"),
        Ok(s) => println!("cargo:warning=modgrad-device: hipcc --genco {src} exited {s}; quant_hip kernels unavailable."),
        Err(e) => println!("cargo:warning=modgrad-device: hipcc --genco {src} failed ({e}); quant_hip kernels unavailable."),
    }
}

/// Compile `kernels/seq_ops.hip` to a standalone code object (`--genco`)
/// loaded at runtime via `hipModuleLoadData` in `backend/seq_hip.rs`.
fn compile_seq_code_object(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "kernels/seq_ops.hip";
    if !Path::new(&hipcc).exists() || !Path::new(src).exists() {
        println!("cargo:warning=modgrad-device: hipcc or {src} missing; seq_hip kernels unavailable.");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    let co = format!("{out_dir}/seq_ops.co");
    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let first_arch = arch_env
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("gfx1201");
    let arch_arg = format!("--offload-arch={first_arch}");
    let status = Command::new(&hipcc)
        .args(["--genco", arch_arg.as_str(), "-O3", src, "-o", &co])
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-cfg=modgrad_seq_co"),
        Ok(s) => println!("cargo:warning=modgrad-device: hipcc --genco {src} exited {s}; seq_hip kernels unavailable."),
        Err(e) => println!("cargo:warning=modgrad-device: hipcc --genco {src} failed ({e}); seq_hip kernels unavailable."),
    }
}

/// Compile `kernels/ops_tape.hip` to a standalone code object (`--genco`)
/// loaded at runtime via `hipModuleLoadData` in `backend/ops_hip.rs`.
fn compile_ops_code_object(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "kernels/ops_tape.hip";
    if !Path::new(&hipcc).exists() || !Path::new(src).exists() {
        println!("cargo:warning=modgrad-device: hipcc or {src} missing; ops_hip kernels unavailable.");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    let co = format!("{out_dir}/ops_tape.co");
    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let first_arch = arch_env
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("gfx1201");
    let arch_arg = format!("--offload-arch={first_arch}");
    let status = Command::new(&hipcc)
        .args(["--genco", arch_arg.as_str(), "-O3", src, "-o", &co])
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-cfg=modgrad_ops_co"),
        Ok(s) => println!("cargo:warning=modgrad-device: hipcc --genco {src} exited {s}; ops_hip kernels unavailable."),
        Err(e) => println!("cargo:warning=modgrad-device: hipcc --genco {src} failed ({e}); ops_hip kernels unavailable."),
    }
}

/// Compile `kernels/rdna4_glimmer.hip` to a standalone code object (`--genco`)
/// loaded at runtime via `hipModuleLoadData` in `backend/rdna4_hip.rs`.
fn compile_rdna4_code_object(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    let src = "kernels/rdna4_glimmer.hip";
    if !Path::new(&hipcc).exists() || !Path::new(src).exists() {
        println!("cargo:warning=modgrad-device: hipcc or {src} missing; rdna4_hip kernels unavailable.");
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");
    let co = format!("{out_dir}/rdna4_glimmer.co");
    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let first_arch = arch_env
        .split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or("gfx1201");
    let arch_arg = format!("--offload-arch={first_arch}");
    let status = Command::new(&hipcc)
        .args(["--genco", arch_arg.as_str(), "-O3", src, "-o", &co])
        .status();
    match status {
        Ok(s) if s.success() => println!("cargo:rustc-cfg=modgrad_rdna4_co"),
        Ok(s) => println!("cargo:warning=modgrad-device: hipcc --genco {src} exited {s}; rdna4_hip kernels unavailable."),
        Err(e) => println!("cargo:warning=modgrad-device: hipcc --genco {src} failed ({e}); rdna4_hip kernels unavailable."),
    }
}

fn compile_hipcc_kernels(rocm: &str) {
    let hipcc = format!("{rocm}/bin/hipcc");
    if !Path::new(&hipcc).exists() {
        println!(
            "cargo:warning=modgrad-device: hipcc not found at {hipcc}; \
             custom kernels will return Unsupported. Set ROCM_PATH if your \
             ROCm install is elsewhere."
        );
        return;
    }

    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by cargo");

    // Compile every `.hip` kernel in `kernels/` into its own .o, then
    // archive them all into a single static lib that propagates via
    // `rustc-link-lib=static=`. Adding a new kernel is just dropping
    // a new file into `kernels/` and a `rerun-if-changed=` line above.
    let kernel_sources = [
        "kernels/rms_norm.hip",
        "kernels/rms_norm_f16.hip",
        "kernels/rms_norm_backward.hip",
        "kernels/dequant_q4k.hip",
        "kernels/matvec_q4k.hip",
        "kernels/matvec_q5k.hip",
        "kernels/matvec_q4k_dp4a.hip",
        "kernels/matvec_q6k.hip",
        "kernels/matvec_q6k_dp4a.hip",
        "kernels/transformer_ops.hip",
        "kernels/sdpa_decode.hip",
        "kernels/sdpa_decode_flash.hip",
        "kernels/per_neuron_glu_batched.hip",
        "kernels/cmm_ops.hip",
        "kernels/adamw.hip",
        "kernels/rope_backward.hip",
        "kernels/super_linear_batched.hip",
    ];

    let arch_env = std::env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1102,gfx1201".to_string());
    let arch_stamp = format!("{out_dir}/rocm_arch.stamp");
    let arch_changed = std::fs::read_to_string(&arch_stamp)
        .map(|prev| prev.trim() != arch_env.trim())
        .unwrap_or(true);
    if arch_changed {
        let _ = std::fs::write(&arch_stamp, arch_env.trim());
    }

    let mut object_files: Vec<String> = Vec::with_capacity(kernel_sources.len());
    for src in kernel_sources {
        if !Path::new(src).exists() {
            println!(
                "cargo:warning=modgrad-device: {src} missing; \
                 skipping hipcc kernel compile."
            );
            return;
        }
        // Strip leading `kernels/` and `.hip` to derive an object
        // name. Matches the previous convention of `<name>.o`.
        let stem = Path::new(src)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("kernel src has utf-8 file stem");
        let obj = format!("{out_dir}/{stem}.o");
        // Skip objects that are newer than their source (build.rs reruns for
        // ANY kernel edit; recompiling all of them costs minutes), unless
        // ROCM_ARCH changed.
        let fresh = !arch_changed
            && match (std::fs::metadata(src), std::fs::metadata(&obj)) {
                (Ok(s), Ok(o)) => matches!((s.modified(), o.modified()), (Ok(sm), Ok(om)) if om > sm),
                _ => false,
            };
        if fresh {
            object_files.push(obj);
            continue;
        }
        // Pass --rocm-path explicitly: on some ROCm 7.x packagings
        // (e.g. Arch hip-runtime-amd 7.2) hipcc's clang does not infer
        // the HIP include dir and fails with "hip/hip_runtime.h file
        // not found", which silently disables every custom kernel.
        let rocm_path_arg = format!("--rocm-path={rocm}");
        let arch_args: Vec<String> = arch_env
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|a| format!("--offload-arch={a}"))
            .collect();
        let mut cmd = Command::new(&hipcc);
        for a in &arch_args {
            cmd.arg(a);
        }
        let status = cmd
            .args([
                rocm_path_arg.as_str(),
                "-O3",
                "-fPIC",
                "-c",
                src,
                "-o",
                &obj,
            ])
            .status();
        match status {
            Ok(s) if s.success() => object_files.push(obj),
            Ok(s) => {
                println!(
                    "cargo:warning=modgrad-device: hipcc exited non-zero ({s}) \
                     while compiling {src}; custom kernels will return Unsupported."
                );
                return;
            }
            Err(e) => {
                println!(
                    "cargo:warning=modgrad-device: failed to invoke hipcc ({e}) \
                     while compiling {src}; custom kernels will return Unsupported."
                );
                return;
            }
        }
    }

    // Archive every .o into one static lib so `rustc-link-lib=static=<name>`
    // can pull them in transitively. `rustc-link-arg=path/to/.o` only
    // attaches to THIS crate's final-link artefacts and does NOT
    // propagate to downstream crates that depend on modgrad-device —
    // `cargo test -p modgrad-compute` would then fail with
    // `undefined symbol: launch_rms_norm`. The static archive avoids
    // that by riding cargo's link-graph the way every other Rust
    // C-stub-ffi crate does.
    let kernel_lib = format!("{out_dir}/libmodgrad_kernels.a");
    let mut ar_args: Vec<String> = vec!["rcs".into(), kernel_lib.clone()];
    ar_args.extend(object_files.iter().cloned());
    let ar_status = Command::new("ar").args(&ar_args).status();
    let ar_ok = matches!(ar_status, Ok(s) if s.success());
    if !ar_ok {
        println!(
            "cargo:warning=modgrad-device: failed to archive kernel objects \
             into {kernel_lib} via `ar`; custom kernels will return Unsupported."
        );
        return;
    }
    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=modgrad_kernels");
    // The kernel .o files reference hipLaunchKernel / __hipRegisterFat…
    // from libamdhip64. The `#[link(name="amdhip64")]` attribute in
    // src/backend/rocm.rs propagates the dynamic-lib link request
    // through cargo to dependents — but only for crates that pull
    // in the rocm FFI code path. Belt-and-braces dylib link too.
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-cfg=modgrad_hipcc_kernels");
}
