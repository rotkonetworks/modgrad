//! A persistent agent around a frozen LM: observe (store an episode with
//! its key facet, text and NoPE K/V), recall by cue, and survive restarts.
//! Working memory and affect consumers come later (llm-memory.md §13.6).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use modgrad_memory::entity::{EntityIndex, Mentions};
use modgrad_memory::episode::{Affect, Cue, EpisodeId, EpisodeStore, Precision, Stamp, StoreConfig};
use modgrad_mouth::facet::LmFacetEncoder;
use serde::{Deserialize, Serialize};

use crate::lm::{FrozenLm, LayerKv, NopeLayer};
use crate::read::Recalled;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub format: u32,
    pub model: String,
    pub key_layer: usize,
    pub kv_layers: Vec<usize>,
    pub key_version: u32,
}

pub struct AgentConfig {
    /// Hidden layer whose pooled, centred state is the episode key.
    pub key_layer: usize,
    /// NoPE layers whose K/V are stored per episode.
    pub kv_layers: Vec<NopeLayer>,
    /// Calibration texts (disjoint from anything stored) for centring keys.
    pub calibration: Vec<String>,
    pub capacity: usize,
}

pub struct Agent<'a> {
    lm: &'a FrozenLm,
    enc: LmFacetEncoder<'a>,
    cfg: AgentConfig,
    store: EpisodeStore,
    texts: HashMap<(u32, u32), String>,
    kv: HashMap<(u32, u32), Vec<LayerKv>>,
    /// Centred, unit-norm per-token key states (late interaction), flat.
    tok: HashMap<(u32, u32), Vec<f32>>,
    /// Mean per-token state of the calibration set (anisotropy centre).
    tok_center: Vec<f32>,
    /// Who each episode is about (empty unless a mention extractor is set).
    entities: EntityIndex,
    mentions: Option<Box<dyn Mentions + 'a>>,
    dir: PathBuf,
    session: u32,
}

fn id_key(id: EpisodeId) -> (u32, u32) { (id.slot, id.generation) }

impl<'a> Agent<'a> {
    fn manifest(lm: &FrozenLm, cfg: &AgentConfig) -> Manifest {
        Manifest { format: 2, model: lm.name.clone(), key_layer: cfg.key_layer,
                   kv_layers: cfg.kv_layers.iter().map(|l| l.index()).collect(), key_version: 1 }
    }

    /// Open (or create) an agent directory. A directory written for another
    /// model or key/K-V layout is refused.
    pub fn open(dir: &Path, lm: &'a FrozenLm, cfg: AgentConfig) -> Result<Agent<'a>, String> {
        std::fs::create_dir_all(dir.join("kv")).map_err(|e| e.to_string())?;
        let calib: Vec<Vec<u32>> = cfg.calibration.iter().map(|t| lm.encode(t)).collect();
        let calib: Vec<&[u32]> = calib.iter().map(|v| v.as_slice()).collect();
        let enc = LmFacetEncoder::new(&lm.model, cfg.key_layer + 1, &lm.name, Precision::F32, 1).calibrated(&calib);
        let d = lm.model.config.model_dim.get();
        let mut tok_center = vec![0.0f32; d];
        let mut rows = 0usize;
        for t in &calib {
            for r in lm.token_hidden(t, cfg.key_layer).chunks(d) {
                for (c, x) in tok_center.iter_mut().zip(r) { *c += x; }
                rows += 1;
            }
        }
        tok_center.iter_mut().for_each(|c| *c /= rows as f32);
        let want = Self::manifest(lm, &cfg);
        let mpath = dir.join("manifest.json");
        let (store, texts, kv, tok, session) = if mpath.exists() {
            let have: Manifest = serde_json::from_str(&std::fs::read_to_string(&mpath).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            if have != want { return Err(format!("agent dir was written for {have:?}, not {want:?}")); }
            let store = EpisodeStore::load_expecting(&dir.join("store.bin"), enc.id(), enc.id()).map_err(|e| e.to_string())?;
            let texts: Vec<((u32, u32), String)> = serde_json::from_str(
                &std::fs::read_to_string(dir.join("texts.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let mut kv = HashMap::new();
            for (k, _) in &texts {
                let p = dir.join("kv").join(format!("{}-{}.bin", k.0, k.1));
                let blob: Vec<LayerKv> = bincode::deserialize(&std::fs::read(&p).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                kv.insert(*k, blob);
            }
            let mut tok = HashMap::new();
            for (k, _) in &texts {
                let p = dir.join("kv").join(format!("tok-{}-{}.bin", k.0, k.1));
                let v: Vec<f32> = bincode::deserialize(&std::fs::read(&p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                tok.insert(*k, v);
            }
            let session: u32 = std::fs::read_to_string(dir.join("session")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
            (store, texts.into_iter().collect(), kv, tok, session + 1)
        } else {
            let d = enc.dim();
            let mut sc = StoreConfig::new(cfg.capacity, enc.id().clone(), d, enc.id().clone(), d);
            sc.index_dim = 2048;
            sc.index_k = 64;
            (EpisodeStore::new(sc), HashMap::new(), HashMap::new(), HashMap::new(), 0)
        };
        let entities = match std::fs::read_to_string(dir.join("entities.json")) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| e.to_string())?,
            Err(_) => EntityIndex::new(),
        };
        Ok(Agent { lm, enc, cfg, store, texts, kv, tok, tok_center, entities, mentions: None, dir: dir.to_path_buf(), session })
    }

    /// Link every observed episode to the entities `m` finds in it.
    pub fn with_mentions(mut self, m: Box<dyn Mentions + 'a>) -> Self { self.mentions = Some(m); self }

    pub fn entities(&self) -> &EntityIndex { &self.entities }

    pub fn session(&self) -> u32 { self.session }
    pub fn len(&self) -> usize { self.store.len() }

    /// Store `text` as an episode: key facet, session context, text, NoPE K/V.
    pub fn observe(&mut self, text: &str) -> EpisodeId { self.observe_with(text, None) }

    /// Store `text` with the environment's time and place; the place label
    /// is the episode's `where_` context.
    pub fn observe_at(&mut self, text: &str, stamp: Stamp) -> EpisodeId { self.observe_with(text, Some(stamp)) }

    fn observe_with(&mut self, text: &str, stamp: Option<Stamp>) -> EpisodeId {
        let toks = self.lm.encode(text);
        let what = self.enc.facet(&toks);
        let context = match &stamp { Some(s) => s.place.clone(), None => format!("conversation session {}", self.session) };
        let where_ = self.enc.facet(&self.lm.encode(&context));
        let id = self.store.store_at(what, where_, Affect::default(), stamp).expect("encoder ids match by construction");
        let kv = self.lm.capture_kv(&toks, &self.cfg.kv_layers);
        let tok = self.token_keys(&toks);
        // Slot reuse: drop whatever the previous occupant left.
        self.texts.retain(|k, _| k.0 != id.slot);
        self.kv.retain(|k, _| k.0 != id.slot);
        self.tok.retain(|k, _| k.0 != id.slot);
        self.texts.insert(id_key(id), text.to_string());
        self.kv.insert(id_key(id), kv);
        self.tok.insert(id_key(id), tok);
        if let Some(m) = &self.mentions {
            let found = m.extract(text);
            self.entities.observe(id, &found);
        }
        id
    }

    /// Centred, unit-norm per-token states at the key layer.
    fn token_keys(&self, toks: &[u32]) -> Vec<f32> {
        let d = self.tok_center.len();
        let mut h = self.lm.token_hidden(toks, self.cfg.key_layer);
        for row in h.chunks_mut(d) {
            for (x, c) in row.iter_mut().zip(&self.tok_center) { *x -= c; }
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            row.iter_mut().for_each(|x| *x /= n);
        }
        h
    }

    /// Late-interaction recall (ColBERT-style MaxSim): an episode's score is
    /// the mean over query tokens of the best cosine against its tokens.
    /// Training-free; matches a question to a statement through shared
    /// entities even when the sentence forms differ.
    pub fn recall_late(&self, query: &str, k: usize) -> (Vec<EpisodeId>, Recalled) {
        let ids: Vec<EpisodeId> = self.recall_late_scored(query, k).into_iter().map(|(id, _)| id).collect();
        let r = self.recalled(&ids);
        (ids, r)
    }

    /// The `k` best episodes for `query` by late interaction, with scores.
    pub fn recall_late_scored(&self, query: &str, k: usize) -> Vec<(EpisodeId, f32)> {
        let d = self.tok_center.len();
        let q = self.token_keys(&self.lm.encode(query));
        let mut scored: Vec<((u32, u32), f32)> = self.tok.iter().map(|(key, s)| {
            let score = q.chunks(d).map(|qr| s.chunks(d)
                .map(|sr| qr.iter().zip(sr).map(|(a, b)| a * b).sum::<f32>())
                .fold(f32::NEG_INFINITY, f32::max)).sum::<f32>() / (q.len() / d) as f32;
            (*key, score)
        }).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.into_iter().take(k).map(|(key, s)| (EpisodeId { slot: key.0, generation: key.1 }, s)).collect()
    }

    /// Episodes about whoever `query` names, oldest first (by stamp time,
    /// then by when they were stored). Several names narrow to the episodes
    /// they share, if any. If `query` contains a place label that some of
    /// them were stamped with, only those are kept (namesakes met at
    /// different places). If `query` quotes one of them (≥ 90% of its words),
    /// only that one. Empty if `query` names no known entity.
    pub fn recall_about(&self, query: &str) -> Vec<EpisodeId> {
        let Some(m) = &self.mentions else { return Vec::new() };
        let ids = self.entities.resolve(&m.extract(query));
        let live = |e: &EpisodeId| self.store.get(*e).is_some();
        let sets: Vec<Vec<EpisodeId>> = ids.iter()
            .map(|id| self.entities.get(*id).unwrap().episodes.iter().copied().filter(live).collect()).collect();
        let Some(first) = sets.first() else { return Vec::new() };
        let shared: Vec<EpisodeId> = first.iter().copied().filter(|e| sets.iter().all(|s| s.contains(e))).collect();
        let mut eps = if shared.is_empty() {
            let mut u: Vec<EpisodeId> = Vec::new();
            for s in &sets { for e in s { if !u.contains(e) { u.push(*e); } } }
            u
        } else { shared };
        let q = query.to_lowercase();
        let here: Vec<EpisodeId> = eps.iter().copied()
            .filter(|e| self.stamp(*e).is_some_and(|s| !s.place.is_empty() && q.contains(&s.place.to_lowercase()))).collect();
        if !here.is_empty() { eps = here; }
        // A question that quotes one episode is about that one.
        let words = |t: &str| t.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect::<Vec<_>>();
        let qw = words(query);
        let quoted: Vec<EpisodeId> = eps.iter().copied().filter(|e| {
            let w = words(self.text(*e).unwrap_or(""));
            !w.is_empty() && w.iter().filter(|x| qw.contains(x)).count() * 10 >= w.len() * 9
        }).collect();
        if quoted.len() == 1 { eps = quoted; }
        eps.sort_by_key(|e| { let ep = self.store.get(*e).unwrap(); (ep.stamp.as_ref().map(|s| s.time), ep.at) });
        eps
    }

    pub fn text(&self, id: EpisodeId) -> Option<&str> { self.texts.get(&id_key(id)).map(String::as_str) }

    pub fn stamp(&self, id: EpisodeId) -> Option<&Stamp> { self.store.get(id)?.stamp.as_ref() }

    /// The `k` best-matching episodes for `query` (by key facet).
    pub fn recall(&self, query: &str, k: usize) -> (Vec<EpisodeId>, Recalled) {
        let cue = Cue { what: Some(self.enc.facet(&self.lm.encode(query))), ..Default::default() };
        let ids: Vec<EpisodeId> = self.store.nearest(&cue, k).expect("same encoder").into_iter().map(|(id, _)| id).collect();
        let recalled = self.recalled(&ids);
        (ids, recalled)
    }

    /// The text and K/V of specific episodes (also used for oracle arms).
    pub fn recalled(&self, ids: &[EpisodeId]) -> Recalled {
        let mut r = Recalled::default();
        for id in ids {
            if let (Some(t), Some(kv)) = (self.texts.get(&id_key(*id)), self.kv.get(&id_key(*id))) {
                r.texts.push(t.clone());
                r.kv.push(kv.clone());
            }
        }
        r
    }

    /// Persist everything atomically (temp file + rename per file).
    pub fn close(self) -> Result<(), String> {
        let w = |p: PathBuf, bytes: Vec<u8>| -> Result<(), String> {
            let tmp = p.with_extension("tmp");
            std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
            std::fs::rename(&tmp, &p).map_err(|e| e.to_string())
        };
        self.store.save(&self.dir.join("store.bin")).map_err(|e| e.to_string())?;
        let texts: Vec<(&(u32, u32), &String)> = self.texts.iter().collect();
        w(self.dir.join("texts.json"), serde_json::to_vec(&texts).map_err(|e| e.to_string())?)?;
        for (k, kv) in &self.kv {
            w(self.dir.join("kv").join(format!("{}-{}.bin", k.0, k.1)), bincode::serialize(kv).map_err(|e| e.to_string())?)?;
        }
        for (k, t) in &self.tok {
            w(self.dir.join("kv").join(format!("tok-{}-{}.bin", k.0, k.1)), bincode::serialize(t).map_err(|e| e.to_string())?)?;
        }
        w(self.dir.join("entities.json"), serde_json::to_vec(&self.entities).map_err(|e| e.to_string())?)?;
        w(self.dir.join("session"), self.session.to_string().into_bytes())?;
        w(self.dir.join("manifest.json"), serde_json::to_vec_pretty(&Self::manifest(self.lm, &self.cfg)).map_err(|e| e.to_string())?)
    }
}
