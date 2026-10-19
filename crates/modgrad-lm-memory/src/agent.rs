//! A persistent agent around a frozen LM: observe (store an episode with
//! its key facet, text and NoPE K/V), recall by cue, and survive restarts.
//! Working memory and affect consumers come later (llm-memory.md §13.6).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use modgrad_memory::entity::{annotate, Coref, EntityIndex, Mention, Mentions, TimeResolver, UpdateJudge};
use modgrad_memory::topic::{idf, TopicIndex, Topics};
use modgrad_memory::episode::{Affect, Cue, EncoderId, EpisodeId, EpisodeStore, Facet, Precision, Stamp, StoreConfig};
use serde::{Deserialize, Serialize};

use crate::lm::{LayerKv, NopeLayer};
use crate::model::MemoryModel;
use crate::read::Recalled;
use crate::recall::{self, AtNamedPlace, Candidate, Current, Narrow, Query, Quoted};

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
    lm: &'a dyn MemoryModel,
    enc: Facets,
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
    judge: Option<Box<dyn UpdateJudge + 'a>>,
    coref: Option<Box<dyn Coref + 'a>>,
    /// Compare a new episode with at most this many earlier ones per entity
    /// (the most similar), not all of them.
    judge_k: Option<usize>,
    /// Resolves relative time expressions against the stamp at write time.
    time: Option<Box<dyn TimeResolver + 'a>>,
    /// Episodes' texts with their time expressions resolved (only those
    /// that had one); the stored text stays as said.
    notes: HashMap<(u32, u32), String>,
    /// What episodes are about (empty unless a topic extractor is set).
    topics: Option<Box<dyn Topics + 'a>>,
    topic_index: TopicIndex,
    /// The current conversation: its turns so far and the names mentioned
    /// in it, most recent last (for coreference).
    conversation: (Vec<String>, Vec<String>),
    /// The current conversation's header (environment's time and place).
    header: String,
    /// Moments of observed turns, taken at `.0` in their live conversation
    /// (ctm-lm.md §13–14). A cache over the conversation log: not persisted,
    /// recomputable, refused if the encoder changes (`Moment::enc`).
    moments: Option<(usize, HashMap<(u32, u32), crate::moments::Moment>)>,
    dir: PathBuf,
    session: u32,
}

fn id_key(id: EpisodeId) -> (u32, u32) { (id.slot, id.generation) }

/// Episode facets: the model's mean-pooled hidden state after block
/// `layer`, minus the calibration texts' mean (pooled states share a large
/// common direction). Carries the encoder id the store checks.
struct Facets { layer: usize, id: EncoderId, center: Vec<f32> }

impl Facets {
    fn calibrated(lm: &dyn MemoryModel, layer: usize, calibration: &[&[u32]]) -> Self {
        assert!(!calibration.is_empty(), "facet calibration set is empty");
        let mut center = vec![0.0f32; lm.model_dim()];
        for t in calibration { for (m, x) in center.iter_mut().zip(lm.pooled_hidden(t, layer)) { *m += x; } }
        let inv = 1.0 / calibration.len() as f32;
        center.iter_mut().for_each(|m| *m *= inv);
        // Layer counts blocks run (as the episode store has always recorded it).
        Facets { layer, id: EncoderId { model: lm.name().to_string(), layer: (layer + 1) as u16, precision: Precision::F32, version: 1 }, center }
    }
    fn id(&self) -> &EncoderId { &self.id }
    fn dim(&self) -> usize { self.center.len() }
    fn facet(&self, lm: &dyn MemoryModel, toks: &[u32]) -> Facet {
        assert!(!toks.is_empty(), "facet of an empty token sequence");
        let mut v = lm.pooled_hidden(toks, self.layer);
        v.iter_mut().zip(&self.center).for_each(|(x, m)| *x -= m);
        Facet { enc: self.id.clone(), v }
    }
}

impl<'a> Agent<'a> {
    fn manifest(lm: &dyn MemoryModel, cfg: &AgentConfig) -> Manifest {
        Manifest { format: 2, model: lm.name().to_string(), key_layer: cfg.key_layer,
                   kv_layers: cfg.kv_layers.iter().map(|l| l.index()).collect(), key_version: 1 }
    }

    /// Open (or create) an agent directory. A directory written for another
    /// model or key/K-V layout is refused.
    pub fn open(dir: &Path, lm: &'a dyn MemoryModel, cfg: AgentConfig) -> Result<Agent<'a>, String> {
        std::fs::create_dir_all(dir.join("kv")).map_err(|e| e.to_string())?;
        let calib: Vec<Vec<u32>> = cfg.calibration.iter().map(|t| lm.encode(t)).collect();
        let calib: Vec<&[u32]> = calib.iter().map(|v| v.as_slice()).collect();
        let enc = Facets::calibrated(lm, cfg.key_layer, &calib);
        let d = lm.model_dim();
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
        // Written by later versions only; absent means none.
        let notes: HashMap<(u32, u32), String> = match std::fs::read_to_string(dir.join("notes.json")) {
            Ok(s) => serde_json::from_str::<Vec<((u32, u32), String)>>(&s).map_err(|e| e.to_string())?.into_iter().collect(),
            Err(_) => HashMap::new(),
        };
        let topic_index = match std::fs::read_to_string(dir.join("topics.json")) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| e.to_string())?,
            Err(_) => TopicIndex::new(),
        };
        Ok(Agent { lm, enc, cfg, store, texts, kv, tok, tok_center, entities, mentions: None, judge: None, coref: None, judge_k: None,
            time: None, notes, topics: None, topic_index, conversation: (Vec::new(), Vec::new()), header: String::new(), moments: None, dir: dir.to_path_buf(), session })
    }

    /// Link every observed episode to the entities `m` finds in it.
    pub fn with_mentions(mut self, m: Box<dyn Mentions + 'a>) -> Self { self.mentions = Some(m); self }

    /// Ask `j`, for each new episode, whether it updates an earlier
    /// still-current episode about one of the same entities.
    pub fn with_judge(mut self, j: Box<dyn UpdateJudge + 'a>) -> Self { self.judge = Some(j); self }

    /// Bound the update judge: each new episode is compared with only its
    /// `k` most similar earlier current episodes of each entity it names
    /// ([`similarity`](Self::similarity)), instead of all of them.
    pub fn with_judge_bound(mut self, k: usize) -> Self { self.judge_k = Some(k); self }

    /// Resolve relative time expressions with `t` when a stamped episode is
    /// stored; the resolved form is the episode's [`note`](Self::note). The
    /// stamp's time must be days since 1970-01-01 (see [`TimeResolver`]).
    pub fn with_time(mut self, t: Box<dyn TimeResolver + 'a>) -> Self { self.time = Some(t); self }

    /// Index every observed episode under its topic keys from `t`, minus
    /// the names the mention extractor finds (if one is set).
    pub fn with_topics(mut self, t: Box<dyn Topics + 'a>) -> Self { self.topics = Some(t); self }

    /// Resolve pronouns at write time with `c`; a turn whose pronoun stands
    /// for a name is linked to that name's entity.
    pub fn with_coref(mut self, c: Box<dyn Coref + 'a>) -> Self { self.coref = Some(c); self }

    /// A new conversation starts: coreference looks back no further.
    pub fn begin_conversation(&mut self) { self.begin_conversation_at(""); }

    /// A new conversation with its header ("On Monday, at the gym."): the
    /// header is part of every turn's moment.
    pub fn begin_conversation_at(&mut self, header: &str) {
        self.conversation = (Vec::new(), Vec::new());
        self.header = header.to_string();
    }

    /// Keep each observed turn's moment (states after block `layer`, taken
    /// in its live conversation).
    pub fn with_moments(mut self, layer: usize) -> Self { self.moments = Some((layer, HashMap::new())); self }

    pub fn moment(&self, id: EpisodeId) -> Option<&crate::moments::Moment> { self.moments.as_ref()?.1.get(&id_key(id)) }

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
        let what = self.enc.facet(self.lm, &toks);
        // No place known (empty label): the session is the context.
        let context = match &stamp { Some(s) if !s.place.is_empty() => s.place.clone(), _ => format!("conversation session {}", self.session) };
        let where_ = self.enc.facet(self.lm, &self.lm.encode(&context));
        let day = stamp.as_ref().map(|s| s.time);
        let id = self.store.store_at(what, where_, Affect::default(), stamp).expect("encoder ids match by construction");
        let kv = self.lm.capture_kv(&toks, &self.cfg.kv_layers);
        let tok = self.token_keys(&toks);
        // Slot reuse: drop whatever the previous occupant left.
        self.texts.retain(|k, _| k.0 != id.slot);
        self.kv.retain(|k, _| k.0 != id.slot);
        self.tok.retain(|k, _| k.0 != id.slot);
        self.notes.retain(|k, _| k.0 != id.slot);
        self.texts.insert(id_key(id), text.to_string());
        if let (Some(t), Some(day)) = (&self.time, day) {
            let refs = t.resolve(text, day);
            if !refs.is_empty() { self.notes.insert(id_key(id), annotate(text, &refs)); }
        }
        self.kv.insert(id_key(id), kv);
        self.tok.insert(id_key(id), tok);
        if let Some((layer, _)) = &self.moments {
            let turns: Vec<String> = self.conversation.0.iter().cloned().chain(std::iter::once(text.to_string())).collect();
            let m = self.lm.capture_moments(*layer, &self.header, &turns).pop().expect("one moment per turn");
            self.moments.as_mut().unwrap().1.retain(|k, _| k.0 != id.slot);
            self.moments.as_mut().unwrap().1.insert(id_key(id), m);
        }
        let found: Option<Vec<Mention>> = self.mentions.as_ref().map(|m| {
            let mut found = m.extract(text);
            if let Some(c) = &self.coref {
                for name in c.resolve(&self.conversation.0, text, &self.conversation.1) {
                    if !found.iter().any(|f| f.surface.eq_ignore_ascii_case(&name)) { found.push(Mention { surface: name, alias_of: None }); }
                }
            }
            found
        });
        if let Some(t) = &self.topics {
            let keys = self.topic_keys(t.as_ref(), text, found.as_deref().unwrap_or(&[]));
            self.topic_index.insert(id, keys);
        }
        if let Some(found) = found {
            for f in &found {
                let n = f.alias_of.clone().unwrap_or_else(|| f.surface.clone());
                self.conversation.1.retain(|x| *x != n);
                self.conversation.1.push(n);
            }
            let linked = self.entities.observe(id, &found);
            if let Some(j) = &self.judge {
                let mut earlier: Vec<EpisodeId> = Vec::new();
                for e in &linked {
                    let mut mine: Vec<EpisodeId> = self.entities.get(*e).unwrap().episodes.iter().copied()
                        .filter(|ep| *ep != id && self.store.get(*ep).is_some() && self.entities.superseded_by(*ep).is_none()).collect();
                    if let Some(k) = self.judge_k && mine.len() > k {
                        // The k most like the new episode (stable on ties: earlier first).
                        let kn = self.tok.get(&id_key(id)).unwrap();
                        let mut scored: Vec<(EpisodeId, f32)> = mine.iter().map(|ep| (*ep, self.similarity_to(kn, &toks, *ep).unwrap_or(f32::NEG_INFINITY))).collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        mine = scored.into_iter().take(k).map(|(ep, _)| ep).collect();
                    }
                    for ep in mine { if !earlier.contains(&ep) { earlier.push(ep); } }
                }
                for ep in earlier {
                    let old = self.texts.get(&id_key(ep)).cloned().unwrap_or_default();
                    if j.updates(&old, text) { self.entities.supersede(ep, id); }
                }
            }
        }
        self.conversation.0.push(text.to_string());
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

    /// The `k` best episodes for `query`: the episodes about whoever it
    /// names ([`resolve`](Self::resolve)), ranked by late interaction
    /// inside; late interaction over everything if it names no one known
    /// (R1's INDEX→LATE). Best first.
    pub fn recall_ranked(&self, query: &str, k: usize) -> Vec<EpisodeId> {
        self.recall_relevant(query, k, &recall::AdmitAll)
    }

    /// [`recall_ranked`](Self::recall_ranked) with scores, keeping only what
    /// `gate` finds relevant (it sees every stored episode's score too). An
    /// empty result means nothing should reach the model (D5).
    pub fn recall_relevant_scored(&self, query: &str, k: usize, gate: &dyn recall::Relevance) -> Vec<(EpisodeId, f32)> {
        let late = self.recall_late_scored(query, usize::MAX);
        let store: Vec<f32> = late.iter().map(|(_, s)| *s).collect();
        let cands: Vec<EpisodeId> = self.resolve(query).into_iter().map(|c| c.id).collect();
        let ranked: Vec<(EpisodeId, f32)> = late.into_iter().filter(|(e, _)| cands.is_empty() || cands.contains(e)).collect();
        gate.admit(ranked, &store).into_iter().take(k).collect()
    }

    pub fn recall_relevant(&self, query: &str, k: usize, gate: &dyn recall::Relevance) -> Vec<EpisodeId> {
        self.recall_relevant_scored(query, k, gate).into_iter().map(|(e, _)| e).collect()
    }

    /// Candidate episodes about whoever `query` names, oldest first (by
    /// stamp time, then by when they were stored). Several names narrow to
    /// the episodes they share, if any. Empty if `query` names no known
    /// entity or no mention extractor is set.
    pub fn resolve(&self, query: &str) -> Vec<Candidate> {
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
        eps.sort_by_key(|e| { let ep = self.store.get(*e).unwrap(); (ep.stamp.as_ref().map(|s| s.time), ep.at) });
        eps.into_iter().map(|id| Candidate { id, text: self.text(id).unwrap_or("").to_string(), stamp: self.stamp(id).cloned() }).collect()
    }

    /// [`resolve`](Self::resolve), then `stages` in order.
    pub fn recall_with(&self, query: &str, past: bool, stages: &[&dyn Narrow]) -> Vec<EpisodeId> {
        recall::run(stages, &Query { text: query, past }, self.resolve(query), &self.entities).into_iter().map(|c| c.id).collect()
    }

    /// Who the query is about, narrowed to a place it names and to an
    /// episode it quotes (E8's v1 rules).
    pub fn recall_about(&self, query: &str) -> Vec<EpisodeId> {
        self.recall_with(query, false, &[&AtNamedPlace, &Quoted { min_share: 0.9 }])
    }

    /// How alike two stored episodes are: late interaction both ways,
    /// averaged. Tokens shared by both texts verbatim (names, mostly) are
    /// skipped, so what's left compares what is said, not who it's about.
    pub fn similarity(&self, a: EpisodeId, b: EpisodeId) -> Option<f32> {
        let ka = self.tok.get(&id_key(a))?;
        self.similarity_to(ka, &self.lm.encode(self.text(a)?), b)
    }

    /// [`similarity`](Self::similarity) of a text (its token keys `ka` and
    /// tokens `ta`) to stored episode `b`.
    fn similarity_to(&self, ka: &[f32], ta: &[u32], b: EpisodeId) -> Option<f32> {
        let d = self.tok_center.len();
        let kb = self.tok.get(&id_key(b))?;
        let tb = self.lm.encode(self.text(b)?);
        let one_way = |kq: &[f32], tq: &[u32], ks: &[f32], ts: &[u32]| -> f32 {
            let rows: Vec<&[f32]> = kq.chunks(d).zip(tq).filter(|(_, t)| !ts.contains(t)).map(|(r, _)| r).collect();
            if rows.is_empty() { return 1.0; }
            rows.iter().map(|qr| ks.chunks(d).map(|sr| qr.iter().zip(sr).map(|(x, y)| x * y).sum::<f32>())
                .fold(f32::NEG_INFINITY, f32::max)).sum::<f32>() / rows.len() as f32
        };
        Some(0.5 * (one_way(ka, ta, kb, &tb) + one_way(kb, &tb, ka, ta)))
    }

    /// `text`'s topic keys without the names in `found`.
    fn topic_keys(&self, t: &dyn Topics, text: &str, found: &[Mention]) -> Vec<String> {
        let names: Vec<String> = found.iter().filter(|m| t.is_name(m)).flat_map(|m| t.keys(&m.surface)).collect();
        t.keys(text).into_iter().filter(|k| !names.contains(k)).collect()
    }

    /// Episodes by what `query` says happened, with who it names as a
    /// weight, not a filter: BM25 over the topic keys (names excluded),
    /// plus `entity_weight` × the inverse episode frequency of each entity
    /// the query names that the episode is linked to (a speaker of half the
    /// conversation adds little, a rarely mentioned name a lot). Best
    /// first; episodes scoring 0 are left out. Empty without a topic
    /// extractor.
    pub fn recall_topic_scored(&self, query: &str, entity_weight: f32) -> Vec<(EpisodeId, f32)> {
        let Some(t) = &self.topics else { return Vec::new() };
        let found = self.mentions.as_ref().map(|m| m.extract(query)).unwrap_or_default();
        let live = |e: &EpisodeId| self.store.get(*e).is_some();
        let mut score: HashMap<(u32, u32), f32> = self.topic_index.score(&self.topic_keys(t.as_ref(), query, &found)).into_iter()
            .filter(|(e, _)| live(e)).map(|(e, s)| (id_key(e), s)).collect();
        if entity_weight != 0.0 {
            let n = self.store.len();
            for e in self.entities.resolve(&found) {
                let eps: Vec<EpisodeId> = self.entities.get(e).unwrap().episodes.iter().copied().filter(live).collect();
                let w = entity_weight * idf(n, eps.len());
                for ep in eps { *score.entry(id_key(ep)).or_default() += w; }
            }
        }
        let mut out: Vec<(EpisodeId, f32)> = score.into_iter().filter(|(_, s)| *s > 0.0)
            .map(|(k, s)| (EpisodeId { slot: k.0, generation: k.1 }, s)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then((a.0.slot, a.0.generation).cmp(&(b.0.slot, b.0.generation))));
        out
    }

    /// The episode's text with its time expressions resolved, if a time
    /// resolver found any when it was stored; otherwise its text.
    pub fn note(&self, id: EpisodeId) -> Option<&str> {
        self.notes.get(&id_key(id)).or_else(|| self.texts.get(&id_key(id))).map(String::as_str)
    }

    /// [`recall_about`](Self::recall_about), then keep only what is
    /// current, or what was updated if `past`.
    pub fn recall_current(&self, query: &str, past: bool) -> Vec<EpisodeId> {
        self.recall_with(query, past, &[&AtNamedPlace, &Quoted { min_share: 0.9 }, &Current])
    }

    pub fn text(&self, id: EpisodeId) -> Option<&str> { self.texts.get(&id_key(id)).map(String::as_str) }

    pub fn stamp(&self, id: EpisodeId) -> Option<&Stamp> { self.store.get(id)?.stamp.as_ref() }

    /// The `k` best-matching episodes for `query` (by key facet).
    pub fn recall(&self, query: &str, k: usize) -> (Vec<EpisodeId>, Recalled) {
        let cue = Cue { what: Some(self.enc.facet(self.lm, &self.lm.encode(query))), ..Default::default() };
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
                r.moments.push(self.moment(*id).map(|m| m.rows.clone()).unwrap_or_default());
                r.stamps.push(self.stamp(*id).cloned());
            }
        }
        r
    }

    /// Persist everything atomically (temp file + rename per file).
    pub fn close(self) -> Result<(), String> { self.save() }

    /// Persist everything now, keeping the agent open (temp file + rename
    /// per file; what [`close`](Self::close) does).
    pub fn save(&self) -> Result<(), String> {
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
        let notes: Vec<(&(u32, u32), &String)> = self.notes.iter().collect();
        w(self.dir.join("notes.json"), serde_json::to_vec(&notes).map_err(|e| e.to_string())?)?;
        w(self.dir.join("topics.json"), serde_json::to_vec(&self.topic_index).map_err(|e| e.to_string())?)?;
        w(self.dir.join("session"), self.session.to_string().into_bytes())?;
        w(self.dir.join("manifest.json"), serde_json::to_vec_pretty(&Self::manifest(self.lm, &self.cfg)).map_err(|e| e.to_string())?)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use modgrad_memory::entity::UpdateJudge;
    use modgrad_memory::episode::Stamp;

    use super::*;
    use crate::lm::LmInputs;
    use crate::mentions::LexicalMentions;
    use crate::moments::Moment;

    /// A model-free stand-in: one token per word, each word a fixed
    /// pseudo-random vector, except that words in one group share it (so
    /// similarity has something to find).
    struct Toy { vocab: RefCell<Vec<String>> }

    const D: usize = 32;
    const GROUPS: &[&[&str]] = &[&["bike", "bicycle"], &["blue", "crimson", "red"]];

    impl Toy {
        fn new() -> Self { Toy { vocab: RefCell::new(Vec::new()) } }
        fn vec_of(&self, t: u32) -> Vec<f32> {
            let w = self.vocab.borrow()[t as usize].clone();
            let seed = GROUPS.iter().position(|g| g.contains(&w.as_str())).map(|g| 1_000_000 + g as u64)
                .unwrap_or_else(|| w.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211)));
            let mut x = seed | 1;
            (0..D).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % 2001) as f32 / 1000.0 - 1.0 }).collect()
        }
    }

    impl MemoryModel for Toy {
        fn name(&self) -> &str { "toy" }
        fn model_dim(&self) -> usize { D }
        fn num_layers(&self) -> usize { 2 }
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut v = self.vocab.borrow_mut();
            text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| {
                let w = w.to_lowercase();
                v.iter().position(|x| *x == w).unwrap_or_else(|| { v.push(w); v.len() - 1 }) as u32
            }).collect()
        }
        fn decode(&self, toks: &[u32]) -> String { toks.iter().map(|t| self.vocab.borrow()[*t as usize].clone()).collect::<Vec<_>>().join(" ") }
        fn pooled_hidden(&self, toks: &[u32], layer: usize) -> Vec<f32> {
            let h = self.token_hidden(toks, layer);
            let mut m = vec![0.0; D];
            for r in h.chunks(D) { for (a, b) in m.iter_mut().zip(r) { *a += b / toks.len() as f32; } }
            m
        }
        fn token_hidden(&self, toks: &[u32], _layer: usize) -> Vec<f32> { toks.iter().flat_map(|t| self.vec_of(*t)).collect() }
        fn capture_kv(&self, _toks: &[u32], _layers: &[NopeLayer]) -> Vec<LayerKv> { Vec::new() }
        fn capture_moments(&self, _layer: usize, _header: &str, _turns: &[String]) -> Vec<Moment> { unimplemented!() }
        fn score(&self, _prompt: &[u32], _c: &[Vec<u32>], _inputs: &LmInputs) -> Vec<f32> { unimplemented!() }
        fn generate(&self, _prompt: &[u32], _inputs: &LmInputs, _max_new: usize, _stop: &[u32]) -> String { unimplemented!() }
    }

    fn cfg() -> AgentConfig {
        AgentConfig { key_layer: 0, kv_layers: Vec::new(), calibration: vec!["an unrelated calibration sentence".into(), "another one here".into()], capacity: 64 }
    }

    fn agent<'a>(lm: &'a Toy, name: &str) -> Agent<'a> {
        let dir = std::env::temp_dir().join(format!("modgrad-agent-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Agent::open(&dir, lm, cfg()).unwrap()
    }

    /// Records every pair it is asked about; never says yes.
    struct Recorder<'r>(&'r RefCell<Vec<(String, String)>>);
    impl UpdateJudge for Recorder<'_> {
        fn updates(&self, older: &str, newer: &str) -> bool { self.0.borrow_mut().push((older.into(), newer.into())); false }
    }

    #[test]
    fn bounded_judge_sees_only_the_most_similar_earlier_episodes() {
        let earlier = ["Ann's cat is fluffy.", "Ann's bike is blue.", "Ann's job is dull."];
        let new = "Ann's bicycle is crimson.";
        for (bound, want) in [(None, 3usize), (Some(1), 1), (Some(5), 3)] {
            let lm = Toy::new();
            let calls = RefCell::new(Vec::new());
            let mut a = agent(&lm, &format!("judge-{want}-{bound:?}")).with_mentions(Box::new(LexicalMentions)).with_judge(Box::new(Recorder(&calls)));
            if let Some(k) = bound { a = a.with_judge_bound(k); }
            for t in earlier { a.observe(t); }
            calls.borrow_mut().clear();
            a.observe(new);
            let got = calls.borrow();
            assert_eq!(got.len(), want, "bound {bound:?}: {got:?}");
            if want == 1 { assert_eq!(got[0].0, "Ann's bike is blue."); }
        }
    }

    #[test]
    fn time_notes_keep_the_text_and_persist() {
        let lm = Toy::new();
        let mut a = agent(&lm, "time").with_time(Box::new(crate::time::RuleTimeResolver));
        // 8 May 2023.
        let x = a.observe_at("Mara: I went to a choir rehearsal yesterday.", Stamp { time: 19485, place: String::new() });
        let y = a.observe_at("Theo: That's lovely.", Stamp { time: 19485, place: String::new() });
        let z = a.observe("No stamp, so yesterday stays as said.");
        assert_eq!(a.text(x), Some("Mara: I went to a choir rehearsal yesterday."));
        assert_eq!(a.note(x), Some("Mara: I went to a choir rehearsal yesterday (7 May 2023)."));
        assert_eq!(a.note(y), a.text(y));
        assert_eq!(a.note(z), a.text(z));
        a.save().unwrap();
        let dir = a.dir.clone();
        drop(a);
        let b = Agent::open(&dir, &lm, cfg()).unwrap();
        assert_eq!(b.note(x), Some("Mara: I went to a choir rehearsal yesterday (7 May 2023)."));
    }

    #[test]
    fn topics_rank_what_happened_and_names_only_weigh() {
        let lm = Toy::new();
        let mut a = agent(&lm, "topic").with_mentions(Box::new(LexicalMentions)).with_topics(Box::new(crate::topics::ContentWords));
        let texts = ["Mara: I went to a choir rehearsal today.", "Theo: I sketched a lighthouse.", "Mara: My sketching class was fun.",
            "Theo: The kids loved the aquarium.", "Mara: Lovely.", "Theo: Mara, see you soon."];
        let ids: Vec<EpisodeId> = texts.iter().map(|t| a.observe(t)).collect();
        // The speaker's name is not a key: only what happened is.
        assert_eq!(a.topic_index.keys(ids[0]).unwrap(), ["went", "choir", "rehearsal", "today"]);
        let topic = a.recall_topic_scored("When did Theo sketch a lighthouse?", 0.0);
        assert_eq!(topic[0].0, ids[1]);
        assert!(topic.iter().all(|(e, _)| *e == ids[1] || *e == ids[2]), "{topic:?}");
        // With the entity weight Theo's other turns join, below the topic
        // match; Mara's sketching turn stays (a filter would drop it).
        let weighted = a.recall_topic_scored("When did Theo sketch a lighthouse?", 1.0);
        assert_eq!(weighted[0].0, ids[1]);
        assert!(weighted.iter().any(|(e, _)| *e == ids[2]) && weighted.iter().any(|(e, _)| *e == ids[3]), "{weighted:?}");
        assert!(agent(&lm, "topic-none").recall_topic_scored("lighthouse", 1.0).is_empty());
    }
}
