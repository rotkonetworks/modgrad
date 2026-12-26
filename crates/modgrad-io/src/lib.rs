//! IO, serialization, memory, and inference backends for the modgrad ML SDK.
//!
//! Pure data types, episodic memory, and model-agnostic inference abstractions.

pub mod types;
pub mod memory;
pub mod episode;
pub mod service;
pub mod telemetry;
#[cfg(not(target_arch = "wasm32"))]
pub mod obs;
// Unix-socket control and the HF Llama loader (modgrad-device's `kfd`
// types) don't exist on wasm32; native is unchanged.
#[cfg(not(target_arch = "wasm32"))]
pub mod control;
pub mod backend;
pub mod safetensors;
pub mod tokenizer;
pub mod byte_logits;
#[cfg(not(target_arch = "wasm32"))]
pub mod hf_llama;
#[cfg(not(target_arch = "wasm32"))]
pub mod hf_qwen;

#[cfg(feature = "onnx")]
pub mod inference;

#[cfg(feature = "rocm")]
pub mod qwen2;
