//! A trained [`Brain`] as one self-describing file: its config, its working
//! memory's config, how it was built, every parameter by name, and free-form
//! metadata for whatever the caller needs to use it again (the task, the
//! seeds of its data). Loads the same on native and wasm32.
//!
//! Layout (little-endian):
//!   b"MGBRAIN1"  u64 header length  header (JSON)  f32 × Σ rows·cols
//! The header is `{brain, mem, build_seed, extensions, tensors: [{name, rows,
//! cols}], meta}`; the f32s follow in `tensors` order.
//!
//! Parameters alone don't rebuild a brain: [`Brain::build`] also draws the
//! sync pairs (which neurons each sync entry multiplies) from its rng. Those
//! draws are integer-only (`SimpleRng::below`), so replaying the build from
//! `build_seed` with the same extensions in the same order gives the same
//! wiring on every platform; [`BrainFile::build`] does that and then loads
//! the tensors by name (`ParamStore::load_named`), refusing any mismatch.

use crate::brain::{Brain, BrainConfig};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{ParamStore, WorkingMemory};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 8] = b"MGBRAIN1";

/// An optional piece added after [`Brain::build`], in the order applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Extension {
    /// [`Brain::with_feed_proj`]
    FeedProj,
    /// [`Brain::with_read_query`]
    ReadQuery,
    /// [`Brain::with_return_inhibition`]
    ReturnInhibition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Shape { name: String, rows: usize, cols: usize }

#[derive(Serialize, Deserialize)]
struct Header {
    brain: BrainConfig,
    mem: serde_json::Value,
    build_seed: u64,
    extensions: Vec<Extension>,
    tensors: Vec<Shape>,
    meta: serde_json::Value,
}

/// A brain's config, build recipe, parameters and metadata.
#[derive(Debug, Clone)]
pub struct BrainFile {
    pub brain: BrainConfig,
    /// The working memory's `Config`, as JSON.
    pub mem: serde_json::Value,
    /// Seed of the `SimpleRng` the brain was built from (build, then each
    /// extension, one rng).
    pub build_seed: u64,
    pub extensions: Vec<Extension>,
    /// Free-form: what the caller needs besides the brain.
    pub meta: serde_json::Value,
    /// `(name, rows, cols, values)` in store order.
    pub tensors: Vec<(String, usize, usize, Vec<f32>)>,
}

impl<M: WorkingMemory> Brain<M> {
    /// [`Brain::build`] then `extensions` in order, all from `rng`: the one
    /// recipe [`BrainFile`] records and replays.
    pub fn build_with(cfg: BrainConfig, mem_cfg: &M::Config, extensions: &[Extension], store: &mut ParamStore, rng: &mut SimpleRng) -> Self {
        let mut b = Self::build(cfg, mem_cfg, store, rng);
        for e in extensions {
            b = match e {
                Extension::FeedProj => b.with_feed_proj(store, rng),
                Extension::ReadQuery => b.with_read_query(store, rng),
                Extension::ReturnInhibition => b.with_return_inhibition(store, rng),
            };
        }
        b
    }
}

impl BrainFile {
    /// Capture `store` (the parameters of a brain built by
    /// [`Brain::build_with`] from `SimpleRng::new(build_seed)`).
    pub fn capture(brain: &BrainConfig, mem: &impl Serialize, build_seed: u64, extensions: &[Extension], store: &ParamStore, meta: serde_json::Value) -> Self {
        BrainFile {
            brain: brain.clone(),
            mem: serde_json::to_value(mem).expect("memory config to JSON"),
            build_seed,
            extensions: extensions.to_vec(),
            meta,
            tensors: store.entries.iter().map(|e| (e.name.clone(), e.rows, e.cols, store.data[e.offset..e.offset + e.rows * e.cols].to_vec())).collect(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let h = Header {
            brain: self.brain.clone(), mem: self.mem.clone(), build_seed: self.build_seed, extensions: self.extensions.clone(),
            tensors: self.tensors.iter().map(|(name, rows, cols, _)| Shape { name: name.clone(), rows: *rows, cols: *cols }).collect(),
            meta: self.meta.clone(),
        };
        let h = serde_json::to_vec(&h).expect("header to JSON");
        let n: usize = self.tensors.iter().map(|t| t.3.len()).sum();
        let mut out = Vec::with_capacity(16 + h.len() + 4 * n);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(h.len() as u64).to_le_bytes());
        out.extend_from_slice(&h);
        for (_, _, _, v) in &self.tensors { for x in v { out.extend_from_slice(&x.to_le_bytes()); } }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 16 || &b[..8] != MAGIC { return Err("not a brain file (magic MGBRAIN1)".into()); }
        let hl = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let body = b.get(16..16usize.checked_add(hl).ok_or("header length overflows")?).ok_or("truncated header")?;
        let h: Header = serde_json::from_slice(body).map_err(|e| format!("header: {e}"))?;
        let mut at = 16 + hl;
        let mut tensors = Vec::with_capacity(h.tensors.len());
        for s in h.tensors {
            let n = s.rows.checked_mul(s.cols).ok_or("tensor size overflows")?;
            let raw = b.get(at..at + 4 * n).ok_or_else(|| format!("truncated at tensor {}", s.name))?;
            tensors.push((s.name, s.rows, s.cols, raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()));
            at += 4 * n;
        }
        if at != b.len() { return Err(format!("{} trailing bytes", b.len() - at)); }
        Ok(BrainFile { brain: h.brain, mem: h.mem, build_seed: h.build_seed, extensions: h.extensions, meta: h.meta, tensors })
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> { std::fs::write(path, self.to_bytes()) }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?)
    }

    /// Rebuild the brain (same wiring: see the module doc) and load its
    /// parameters. Errors if any tensor's name or shape differs.
    pub fn build<M: WorkingMemory>(&self) -> Result<(Brain<M>, ParamStore), String> where M::Config: DeserializeOwned {
        let mem: M::Config = serde_json::from_value(self.mem.clone()).map_err(|e| format!("memory config: {e}"))?;
        let mut store = ParamStore::new();
        let b = Brain::<M>::build_with(self.brain.clone(), &mem, &self.extensions, &mut store, &mut SimpleRng::new(self.build_seed));
        for (name, rows, cols, _) in &self.tensors {
            let e = store.entries.iter().find(|e| &e.name == name).ok_or_else(|| format!("checkpoint tensor {name} not in model"))?;
            if (e.rows, e.cols) != (*rows, *cols) { return Err(format!("{name}: {rows}×{cols} vs model {}×{}", e.rows, e.cols)); }
        }
        let named: Vec<(String, Vec<f32>)> = self.tensors.iter().map(|(n, _, _, v)| (n.clone(), v.clone())).collect();
        store.load_named(&named)?;
        Ok((b, store))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::tests::small_cfg_pointer;
    use modgrad_autograd::{Eager, Ops, Tensor};
    use modgrad_ctm::cmm::NoMemory;

    /// Save → bytes → load rebuilds the same brain: identical parameters and
    /// identical ticks (so the same sync wiring), with the extensions.
    #[test]
    fn round_trip_rebuilds_the_same_brain() {
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let ext = [Extension::FeedProj, Extension::ReadQuery];
        let mut store = ParamStore::new();
        let b = Brain::<NoMemory>::build_with(cfg.clone(), &(), &ext, &mut store, &mut SimpleRng::new(77));
        // "Train": move every parameter off its init.
        for (i, x) in store.data.iter_mut().enumerate() { *x += ((i * 7 % 13) as f32 - 6.0) * 0.01; }
        let f = BrainFile::capture(&cfg, &(), 77, &ext, &store, serde_json::json!({"task": "test"}));
        let bytes = f.to_bytes();
        let g = BrainFile::from_bytes(&bytes).unwrap();
        assert_eq!(g.meta["task"], "test");
        assert_eq!(g.extensions, ext);
        let (b2, s2) = g.build::<NoMemory>().unwrap();
        assert_eq!(s2.data, store.data);
        let run = |b: &Brain<NoMemory>, s: &ParamStore| {
            let mut e = Eager;
            let p = s.lift(&mut e);
            let mut st = b.init(&mut e, &p, 1);
            let x = e.constant(Tensor::from_slice(&(0..9 * 6).map(|i| (i as f32 * 0.37).sin()).collect::<Vec<_>>(), 9, 6));
            let out = b.chunk_ticks(&mut e, &p, &mut st, &x, 1, 9, 3);
            out.into_iter().flat_map(|(a, z)| a.data.into_iter().chain(z.data)).collect::<Vec<f32>>()
        };
        assert_eq!(run(&b, &store), run(&b2, &s2));
        // A different build seed is a different wiring: refused nowhere, but
        // visibly not the same brain.
        let mut h = g.clone();
        h.build_seed = 78;
        let (b3, s3) = h.build::<NoMemory>().unwrap();
        assert_ne!(run(&b, &store), run(&b3, &s3));
    }

    #[test]
    fn corrupt_files_are_refused() {
        let cfg = BrainConfig { persist: false, ..small_cfg_pointer(6) };
        let mut store = ParamStore::new();
        Brain::<NoMemory>::build_with(cfg.clone(), &(), &[], &mut store, &mut SimpleRng::new(1));
        let bytes = BrainFile::capture(&cfg, &(), 1, &[], &store, serde_json::Value::Null).to_bytes();
        assert!(BrainFile::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        assert!(BrainFile::from_bytes(b"MGBRAIN0........").is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(BrainFile::from_bytes(&extra).is_err());
        // Extensions recorded but tensors without them: a mismatched model.
        let mut f = BrainFile::from_bytes(&bytes).unwrap();
        f.extensions = vec![Extension::ReadQuery];
        let err = f.build::<NoMemory>().err().expect("a mismatched model");
        assert!(err.contains("missing brain.ptr.read_q"), "{err}");
    }
}
