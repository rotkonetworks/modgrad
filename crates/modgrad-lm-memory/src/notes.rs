//! Notes the brain writes for itself and chases at question time (C28g as
//! a library). A frozen LM is the tap: what is said is run through it in
//! its live context, and its rows after block `layer` are what the brains
//! perceive. A writer [`Brain`] turns each line's rows into one note entry
//! (`slots` rows, the line written alone, its state fresh: C28's `iso`
//! store). At question time a reader [`Brain`] perceives [question rows;
//! the notes' entries], thinks over the question alone for a few ticks,
//! then chases ([`crate::chase`]): hop 1 is its first tick's top note, each
//! later hop is fed the previous pick's entry (read uniformly) with every
//! note picked so far masked out of its pointer, read after `dwell` ticks.
//! The recalled notes' text is what an answering LM is handed.
//!
//! Three layers, each usable alone:
//! - [`NoteSpec`] + [`NoteBrains`]: a trained writer/reader pair and how it
//!   was built (checkpoint: `brains.json` beside `writer.bin` and
//!   `reader.bin`, bincode `Vec<f32>` parameter values; the bench
//!   `c28_episodic_write` writes it with `C28_SAVE`). Rows in, entries and
//!   rankings out; no LM.
//! - [`NoteMemory`]: the tap LM + the brains + an append-only store of
//!   notes (entry, normalised tap rows, source text, episode, time),
//!   persisted per note like [`crate::Agent`].
//! - [`NoteChat`]: a `modgrad_serve::LanguageModel` on top (the chat
//!   server's other backend beside [`crate::MemoryChat`]).
//!
//! Rows are taken in context: within an episode every observed line is
//! appended to a running transcript ("<header>\n" per session, "User:
//! <line>\n" per line, the format the brains were trained on) and its rows
//! are the transcript's last rows, so a causal LM gives the rows it would
//! give the whole episode at once (C25's cache).

use std::path::{Path, PathBuf};

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, ParamStore};
use modgrad_serve::{ChatMessage, Generation, LanguageModel, Role};
use serde::{Deserialize, Serialize};

use crate::brain::{Brain, BrainConfig};
use crate::chase::{Chase, Span, Spans};
use crate::lm::LmInputs;
use crate::model::MemoryModel;

/// Checkpoint format version.
pub const FORMAT: u32 = 1;

/// How the writer stores a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Store {
    /// The line's rows themselves (no writer; C28's control).
    Raw,
    /// The writer's entry for the line alone, its state fresh per line.
    Iso,
}

/// Everything that rebuilds a trained writer/reader pair around its saved
/// parameter values: the stores hold values only, and the build order and
/// seed fix the sync pairings, which are not parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteSpec {
    pub format: u32,
    /// The tap LM (by name; a model with another name is refused) and the
    /// block whose output rows the brains perceive.
    pub model: String,
    pub layer: usize,
    pub writer: BrainConfig,
    pub reader: BrainConfig,
    /// Both brains' CMM bank.
    pub memory: CmmConfig,
    /// Build: one `SimpleRng::new(seed)`; the reader, its feed projection,
    /// then the writer, in that order.
    pub seed: u64,
    /// Return inhibition on the reader, from its own `SimpleRng` seed.
    #[serde(default)]
    pub inhibit: Option<u64>,
    /// Row normalisation: `(x − mu) / rms`, the training rows' per-dim mean
    /// and overall rms. Applied to line and question rows alike.
    pub mu: Vec<f32>,
    pub rms: f32,
    pub store: Store,
    /// Writer ticks per line.
    pub write_ticks: usize,
    /// Question-only reader ticks before the notes are perceived.
    pub question_ticks: usize,
    /// The tick at which hop 2 is read (C28g's K; dwell = K − 1).
    pub read_k: usize,
    /// How it was trained (arm, snap, visited mask, steps, data): reported,
    /// not used to run.
    #[serde(default)]
    pub provenance: serde_json::Value,
    /// Each store's parameter layout `(name, rows, cols)`, checked on load.
    #[serde(default)]
    pub writer_layout: Vec<(String, usize, usize)>,
    #[serde(default)]
    pub reader_layout: Vec<(String, usize, usize)>,
}

impl NoteSpec {
    /// The chase a recall of `hops` hops runs.
    pub fn chase(&self, hops: usize) -> Chase { Chase::held(hops, self.read_k.max(2) - 1) }
}

fn layout(s: &ParamStore) -> Vec<(String, usize, usize)> { s.entries.iter().map(|e| (e.name.clone(), e.rows, e.cols)).collect() }

/// One hop of a recall: the picked note and every candidate's score at the
/// pick tick, best first (notes picked at earlier hops score 0, last).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hop {
    pub pick: usize,
    pub ranked: Vec<(usize, f32)>,
}

/// A trained writer and reader (see the module doc).
pub struct NoteBrains {
    pub spec: NoteSpec,
    pub writer: Brain<CmmMemory>,
    pub wstore: ParamStore,
    pub reader: Brain<CmmMemory>,
    pub rstore: ParamStore,
}

impl NoteBrains {
    /// Fresh (untrained) brains for `spec`, built in the checkpoint's
    /// order. The layouts in the returned spec are filled in.
    pub fn build(mut spec: NoteSpec) -> Self {
        assert_eq!(spec.writer.d_lm, spec.reader.d_lm);
        assert_eq!(spec.mu.len(), spec.reader.d_lm, "mu is per LM dim");
        let mut rng = SimpleRng::new(spec.seed);
        let mut rstore = ParamStore::new();
        let reader = Brain::<CmmMemory>::build(spec.reader.clone(), &spec.memory, &mut rstore, &mut rng).with_feed_proj(&mut rstore, &mut rng);
        let reader = match spec.inhibit { Some(s) => reader.with_return_inhibition(&mut rstore, &mut SimpleRng::new(s)), None => reader };
        let mut wstore = ParamStore::new();
        let writer = Brain::<CmmMemory>::build(spec.writer.clone(), &spec.memory, &mut wstore, &mut rng);
        spec.writer_layout = layout(&wstore);
        spec.reader_layout = layout(&rstore);
        NoteBrains { spec, writer, wstore, reader, rstore }
    }

    /// Save to `dir` (`brains.json`, `writer.bin`, `reader.bin`).
    pub fn save(&self, dir: &Path) -> Result<(), String> { save_checkpoint(dir, &self.spec, &self.wstore, &self.rstore) }

    /// Load a checkpoint: rebuild from its spec, check the layouts, then
    /// take the saved values.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let spec: NoteSpec = serde_json::from_slice(&std::fs::read(dir.join("brains.json")).map_err(|e| format!("{}: {e}", dir.display()))?)
            .map_err(|e| e.to_string())?;
        if spec.format != FORMAT { return Err(format!("checkpoint format {} (this build reads {FORMAT})", spec.format)); }
        let (wl, rl) = (spec.writer_layout.clone(), spec.reader_layout.clone());
        let mut b = Self::build(spec);
        if b.spec.writer_layout != wl || b.spec.reader_layout != rl { return Err("checkpoint layout differs from what its spec builds".into()); }
        let w: Vec<f32> = bincode::deserialize(&std::fs::read(dir.join("writer.bin")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let r: Vec<f32> = bincode::deserialize(&std::fs::read(dir.join("reader.bin")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        if w.len() != b.wstore.data.len() || r.len() != b.rstore.data.len() {
            return Err(format!("checkpoint holds {} / {} values, the spec builds {} / {}", w.len(), r.len(), b.wstore.data.len(), b.rstore.data.len()));
        }
        b.wstore.data = w;
        b.rstore.data = r;
        Ok(b)
    }

    pub fn d(&self) -> usize { self.spec.reader.d_lm }

    /// A 64-bit FNV-1a of the spec and both stores' values: a store of
    /// notes written by one pair is refused by another.
    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut eat = |b: &[u8]| for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); };
        eat(serde_json::to_string(&(&self.spec.model, self.spec.layer, &self.spec.store, self.spec.write_ticks, self.spec.seed)).unwrap().as_bytes());
        for v in self.wstore.data.iter().chain(&self.rstore.data).chain(&self.spec.mu) { eat(&v.to_le_bytes()); }
        eat(&self.spec.rms.to_le_bytes());
        h
    }

    /// Tap rows → the brains' rows, in place.
    pub fn normalize(&self, rows: &mut [f32]) {
        let d = self.d();
        assert_eq!(rows.len() % d, 0);
        for (j, x) in rows.iter_mut().enumerate() { *x = (*x - self.spec.mu[j % d]) / self.spec.rms; }
    }

    /// One note's entry from a line's normalised rows (`[n × d]`):
    /// `[rows × d]` (`slots` rows for `iso`, the line's own for `raw`).
    pub fn write(&self, rows: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(rows.len(), n * self.d());
        match self.spec.store {
            Store::Raw => rows.to_vec(),
            Store::Iso => {
                let mut e = Eager;
                let p = self.wstore.lift(&mut e);
                let mut st = self.writer.init(&mut e, &p, 1);
                let x = e.constant(Tensor::from_slice(rows, n, self.d()));
                let out = self.writer.chunk(&mut e, &p, &mut st, &x, 1, n, self.spec.write_ticks);
                e.to_tensor(&out).data
            }
        }
    }

    /// The reader over [question rows; entries] (normalised; `entries[i]`
    /// is `[r_i × d]`): `hops` hops (at most the number of entries) of the
    /// chase, indices into `entries`.
    pub fn read(&self, question: &[f32], qn: usize, entries: &[&[f32]], hops: usize) -> Vec<Hop> {
        let d = self.d();
        assert_eq!(question.len(), qn * d);
        if entries.is_empty() || hops == 0 { return Vec::new(); }
        let hops = hops.min(entries.len());
        let mut rows = question.to_vec();
        let mut spans = Vec::with_capacity(entries.len());
        for en in entries {
            assert!(!en.is_empty() && en.len() % d == 0, "an entry is whole rows");
            let lo = rows.len() / d;
            rows.extend_from_slice(en);
            spans.push(Span::new(lo, rows.len() / d));
        }
        let c = rows.len() / d;
        let mut e = Eager;
        let p = self.rstore.lift(&mut e);
        let mut st = self.reader.init(&mut e, &p, 1);
        if self.spec.question_ticks > 0 {
            let xq = e.constant(Tensor::from_slice(question, qn, d));
            self.reader.chunk_ticks(&mut e, &p, &mut st, &xq, 1, qn, self.spec.question_ticks);
        }
        let x = e.constant(Tensor::from_slice(&rows, c, d));
        let spans = Spans::new(c, vec![spans]);
        let out = self.reader.chase(&mut e, &p, &mut st, &x, &spans, &self.spec.chase(hops));
        out.picks.iter().zip(&out.scores).map(|(pk, sc)| {
            let s = &sc[0];
            let mut ranked: Vec<(usize, f32)> = s.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            Hop { pick: pk[0], ranked }
        }).collect()
    }
}

/// [`NoteBrains::save`] from parts (a trainer that holds the brains and
/// their stores separately). `spec` must be the one [`NoteBrains::build`]
/// returned for these stores (its layouts filled in).
pub fn save_checkpoint(dir: &Path, spec: &NoteSpec, wstore: &ParamStore, rstore: &ParamStore) -> Result<(), String> {
    if spec.writer_layout != layout(wstore) || spec.reader_layout != layout(rstore) { return Err("spec layouts do not match the stores".into()); }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    write_atomic(&dir.join("writer.bin"), &bincode::serialize(&wstore.data).map_err(|e| e.to_string())?)?;
    write_atomic(&dir.join("reader.bin"), &bincode::serialize(&rstore.data).map_err(|e| e.to_string())?)?;
    write_atomic(&dir.join("brains.json"), &serde_json::to_vec_pretty(spec).map_err(|e| e.to_string())?)
}

fn write_atomic(p: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, p).map_err(|e| e.to_string())
}

/// One stored note.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteMeta {
    pub id: u32,
    pub episode: u32,
    /// The environment's time when it was observed (seconds; the caller's clock).
    pub time: u64,
    /// The source line, with its session header when there was one (what
    /// an answering LM is handed).
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NoteRows {
    /// The writer's entry, `[entry_rows × d]`.
    entry: Vec<f32>,
    /// The line's normalised tap rows, `[n × d]` (kept so the notes can be
    /// rewritten by another writer).
    rows: Vec<f32>,
    n: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct NotesManifest { format: u32, model: String, layer: usize, brains: String }

/// The tap LM, the brains and the notes (see the module doc).
pub struct NoteMemory<'a> {
    pub tap: &'a dyn MemoryModel,
    pub brains: NoteBrains,
    meta: Vec<NoteMeta>,
    rows: Vec<NoteRows>,
    /// The current episode's transcript (the tap's context for new lines).
    context: Vec<u32>,
    header: String,
    episode: u32,
    /// The transcript restarts (from the current session's header) past this.
    pub max_context: usize,
    dir: Option<PathBuf>,
}

impl<'a> NoteMemory<'a> {
    /// An in-memory store.
    pub fn new(tap: &'a dyn MemoryModel, brains: NoteBrains) -> Result<Self, String> {
        if tap.name() != brains.spec.model { return Err(format!("brains were trained on {}, not {}", brains.spec.model, tap.name())); }
        if tap.model_dim() != brains.d() { return Err(format!("brains read width {}, the tap is {}", brains.d(), tap.model_dim())); }
        if brains.spec.layer >= tap.num_layers() { return Err(format!("tap layer {} past {} blocks", brains.spec.layer, tap.num_layers())); }
        Ok(NoteMemory { tap, brains, meta: Vec::new(), rows: Vec::new(), context: Vec::new(), header: String::new(), episode: 0, max_context: 2048, dir: None })
    }

    /// Open (or create) a persistent store in `dir`; one written with
    /// other brains or another tap is refused. Each open starts a new
    /// episode.
    pub fn open(dir: &Path, tap: &'a dyn MemoryModel, brains: NoteBrains) -> Result<Self, String> {
        let mut m = Self::new(tap, brains)?;
        std::fs::create_dir_all(dir.join("notes")).map_err(|e| e.to_string())?;
        let want = m.manifest();
        let mp = dir.join("manifest.json");
        if mp.exists() {
            let have: NotesManifest = serde_json::from_slice(&std::fs::read(&mp).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            if have != want { return Err(format!("note store was written for {have:?}, not {want:?}")); }
            m.meta = serde_json::from_slice(&std::fs::read(dir.join("notes.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            for n in &m.meta {
                let b = std::fs::read(dir.join("notes").join(format!("{}.bin", n.id))).map_err(|e| e.to_string())?;
                m.rows.push(bincode::deserialize(&b).map_err(|e| e.to_string())?);
            }
            m.episode = m.meta.iter().map(|n| n.episode + 1).max().unwrap_or(0);
        }
        m.dir = Some(dir.to_path_buf());
        m.persist_manifest()?;
        Ok(m)
    }

    fn manifest(&self) -> NotesManifest {
        NotesManifest { format: FORMAT, model: self.brains.spec.model.clone(), layer: self.brains.spec.layer, brains: format!("{:016x}", self.brains.fingerprint()) }
    }

    fn persist_manifest(&self) -> Result<(), String> {
        let Some(dir) = &self.dir else { return Ok(()) };
        write_atomic(&dir.join("manifest.json"), &serde_json::to_vec_pretty(&self.manifest()).map_err(|e| e.to_string())?)
    }

    pub fn len(&self) -> usize { self.meta.len() }
    pub fn is_empty(&self) -> bool { self.meta.is_empty() }
    pub fn notes(&self) -> &[NoteMeta] { &self.meta }
    pub fn note(&self, id: u32) -> &NoteMeta { &self.meta[id as usize] }
    pub fn episode(&self) -> u32 { self.episode }

    /// The writer's entry of note `id`, `[rows × d]`.
    pub fn entry(&self, id: u32) -> &[f32] { &self.rows[id as usize].entry }

    /// Note `id`'s normalised tap rows and their count.
    pub fn line_rows(&self, id: u32) -> (&[f32], usize) { let r = &self.rows[id as usize]; (&r.rows, r.n) }

    /// The notes of episode `ep`, oldest first.
    pub fn episode_notes(&self, ep: u32) -> Vec<u32> { self.meta.iter().filter(|n| n.episode == ep).map(|n| n.id).collect() }

    /// Start a new episode (a new transcript; earlier notes stay).
    pub fn begin_episode(&mut self) -> u32 {
        if self.meta.last().is_some_and(|n| n.episode == self.episode) { self.episode += 1; }
        self.context.clear();
        self.header.clear();
        self.episode
    }

    /// Start a session within the episode: `header` (e.g. "On 3 January
    /// 2026, Accra.") enters the transcript and prefixes its notes' text.
    pub fn begin_session(&mut self, header: &str) {
        self.header = header.trim().to_string();
        if !self.header.is_empty() { self.context.extend(self.tap.encode(&format!("{}\n", self.header))); }
    }

    /// Observe a line now (seconds since the Unix epoch).
    pub fn observe(&mut self, text: &str) -> Result<u32, String> {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        self.observe_at(text, t)
    }

    /// Observe a line: its tap rows in the episode's transcript, the
    /// writer's entry, appended as a note (and persisted).
    pub fn observe_at(&mut self, text: &str, time: u64) -> Result<u32, String> {
        let toks = self.tap.encode(&format!("User: {}\n", text.trim()));
        if toks.is_empty() { return Err("empty line".into()); }
        if self.context.len() + toks.len() > self.max_context {
            self.context.clear();
            if !self.header.is_empty() { self.context.extend(self.tap.encode(&format!("{}\n", self.header))); }
        }
        self.context.extend_from_slice(&toks);
        let d = self.brains.d();
        let h = self.tap.token_hidden(&self.context, self.brains.spec.layer);
        let n = toks.len();
        let mut rows = h[h.len() - n * d..].to_vec();
        self.brains.normalize(&mut rows);
        let entry = self.brains.write(&rows, n);
        let id = self.meta.len() as u32;
        let text = if self.header.is_empty() { text.trim().to_string() } else { format!("{} {}", self.header, text.trim()) };
        self.meta.push(NoteMeta { id, episode: self.episode, time, text });
        self.rows.push(NoteRows { entry, rows, n });
        if let Some(dir) = &self.dir {
            write_atomic(&dir.join("notes").join(format!("{id}.bin")), &bincode::serialize(&self.rows[id as usize]).map_err(|e| e.to_string())?)?;
            write_atomic(&dir.join("notes.json"), &serde_json::to_vec(&self.meta).map_err(|e| e.to_string())?)?;
        }
        Ok(id)
    }

    /// A question's normalised tap rows (alone, "User: <q>\n") and their count.
    pub fn question_rows(&self, question: &str) -> (Vec<f32>, usize) {
        let toks = self.tap.encode(&format!("User: {}\n", question.trim()));
        let mut rows = self.tap.token_hidden(&toks, self.brains.spec.layer);
        self.brains.normalize(&mut rows);
        (rows, toks.len())
    }

    /// Chase `hops` hops through every note.
    pub fn recall(&self, question: &str, hops: usize) -> Vec<Hop> {
        let ids: Vec<u32> = (0..self.meta.len() as u32).collect();
        self.recall_among(question, hops, &ids)
    }

    /// Chase `hops` hops through the notes `ids`; picks and rankings are
    /// note ids.
    pub fn recall_among(&self, question: &str, hops: usize, ids: &[u32]) -> Vec<Hop> {
        let (q, qn) = self.question_rows(question);
        self.recall_rows(&q, qn, hops, ids)
    }

    /// [`Self::recall_among`] from a question's rows ([`Self::question_rows`]).
    pub fn recall_rows(&self, q: &[f32], qn: usize, hops: usize, ids: &[u32]) -> Vec<Hop> {
        let entries: Vec<&[f32]> = ids.iter().map(|&i| self.entry(i)).collect();
        self.brains.read(q, qn, &entries, hops).into_iter()
            .map(|h| Hop { pick: ids[h.pick] as usize, ranked: h.ranked.into_iter().map(|(j, s)| (ids[j] as usize, s)).collect() })
            .collect()
    }

    /// The notes' texts, in the order given.
    pub fn texts(&self, ids: &[usize]) -> Vec<String> { ids.iter().map(|&i| self.meta[i].text.clone()).collect() }

    /// Recall `hops` hops over every note and answer from the picked notes
    /// with `answerer` (greedy, up to `max_new` tokens).
    pub fn answer(&self, answerer: &dyn MemoryModel, question: &str, hops: usize, max_new: usize) -> (String, Vec<Hop>) {
        let hs = self.recall(question, hops);
        let notes = self.texts(&hs.iter().map(|h| h.pick).collect::<Vec<_>>());
        (answer_from(answerer, &notes, question, max_new), hs)
    }
}

/// The answering prompt (C26's): each note on its own line, then
/// "User: <question>\nAssistant:".
pub fn ask_prompt(notes: &[String], question: &str) -> String {
    let n: String = notes.iter().map(|l| format!("{l}\n")).collect();
    format!("{n}User: {question}\nAssistant:")
}

/// Greedy answer from `notes` (stops at a new line or "\nUser:").
pub fn answer_from(lm: &dyn MemoryModel, notes: &[String], question: &str, max_new: usize) -> String {
    lm.generate(&lm.encode(&ask_prompt(notes, question)), &LmInputs::default(), max_new, &lm.encode("\nUser:"))
}

/// Multiple choice (C26b): each choice's mean log-prob per token as the
/// reply after [`ask_prompt`]. The answer is right if it scores highest.
pub fn choose(lm: &dyn MemoryModel, notes: &[String], question: &str, choices: &[String]) -> Vec<f32> {
    let p = lm.encode(&ask_prompt(notes, question));
    let conts: Vec<Vec<u32>> = choices.iter().map(|c| lm.encode(&format!(" {}", c.trim()))).collect();
    lm.score(&p, &conts, &LmInputs::default())
}

/// A chat server backed by a [`NoteMemory`]: each reply chases `hops`
/// hops through every note for the newest user message, hands the picked
/// notes' text to `answerer` ahead of the prompt, then observes the user
/// message as a new note (replies are not stored: they are the model's,
/// not the world's).
pub struct NoteChat<'a> {
    pub memory: NoteMemory<'a>,
    pub answerer: &'a dyn MemoryModel,
    pub hops: usize,
    /// Messages → prompt text (the model's chat template).
    pub template: Box<dyn Fn(&[ChatMessage]) -> String + 'a>,
    pub stop: String,
    pub context_len: usize,
    /// The environment's time for what is observed now.
    pub now: Box<dyn Fn() -> u64 + 'a>,
}

impl LanguageModel for NoteChat<'_> {
    fn name(&self) -> &str { self.answerer.name() }
    fn context_len(&self) -> usize { self.context_len }
    fn generate(&mut self, messages: &[ChatMessage], max_tokens: usize, wrap: bool,
                on_delta: &mut dyn FnMut(&str)) -> Result<Generation, String> {
        let query = messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.content.clone()).ok_or("no user message")?;
        let t0 = std::time::Instant::now();
        let hops = self.memory.recall(&query, self.hops);
        let notes = self.memory.texts(&hops.iter().map(|h| h.pick).collect::<Vec<_>>());
        let prefix = if notes.is_empty() { Vec::new() } else { self.answerer.encode(&notes.iter().map(|l| format!("{l}\n")).collect::<String>()) };
        let prompt_text = if wrap { (self.template)(messages) } else { query.clone() };
        let prompt = self.answerer.encode(&prompt_text);
        let inputs = LmInputs { prefix, ..Default::default() };
        let answer = self.answerer.generate(&prompt, &inputs, max_tokens, &self.answerer.encode(&self.stop));
        on_delta(&answer);
        let t = (self.now)();
        self.memory.observe_at(&query, t)?;
        let output_tokens = self.answerer.encode(&answer).len();
        Ok(Generation { answer, thinking: String::new(), prompt_tokens: prompt.len() + inputs.prefix.len(), output_tokens,
            tok_per_s: output_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-9) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_ctm::cmm::CtmCoreConfig;

    fn spec(d: usize, model: &str, store: Store) -> NoteSpec {
        let cfg = BrainConfig {
            d_lm: d, heads: 2, d_head: 4, n_action: 8, slots: 2, pairs_per_slot: 4, slot_rank: 3,
            persist: false, gate_bias: 0.0, pointer: true, ptr_dim: 4, ptr_temp: 1.0, ptr_keep: false,
            core: CtmCoreConfig { d_in: 6, d: 8, m_s: 3, nlm_hidden: 2, n_sync: 2, out_dims: 1, syn_depth: 1 },
        };
        NoteSpec {
            format: FORMAT, model: model.into(), layer: 0, writer: cfg.clone(), reader: cfg,
            memory: CmmConfig { m_l: 2, blocks: 1, heads: 2, ..Default::default() }, seed: 0xC28, inhibit: None,
            mu: (0..d).map(|i| i as f32 * 0.01).collect(), rms: 1.5, store, write_ticks: 2, question_ticks: 2, read_k: 4,
            provenance: serde_json::Value::Null, writer_layout: Vec::new(), reader_layout: Vec::new(),
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("modgrad-notes-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Perturb a store so a reload that ignored the saved values would show.
    fn shake(s: &mut ParamStore, k: f32) { for (i, x) in s.data.iter_mut().enumerate() { *x += k * (((i * 7919) % 13) as f32 - 6.0) / 13.0; } }

    #[test]
    fn checkpoint_round_trips() {
        let lm = crate::lm::tiny_lm(5);
        let d = lm.model.config.model_dim.get();
        let mut b = NoteBrains::build(spec(d, &lm.name, Store::Iso));
        shake(&mut b.wstore, 0.3);
        shake(&mut b.rstore, 0.2);
        let dir = scratch("ckpt");
        b.save(&dir).unwrap();
        let l = NoteBrains::load(&dir).unwrap();
        assert_eq!(l.wstore.data, b.wstore.data);
        assert_eq!(l.rstore.data, b.rstore.data);
        assert_eq!(l.fingerprint(), b.fingerprint());
        let rows: Vec<f32> = (0..3 * d).map(|i| (i as f32 * 0.37).sin()).collect();
        assert_eq!(l.write(&rows, 3), b.write(&rows, 3));
        // A spec whose build no longer matches its saved layout is refused.
        let mut bad: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("brains.json")).unwrap()).unwrap();
        bad["writer"]["slots"] = serde_json::json!(4);
        bad["writer"]["core"]["d"] = serde_json::json!(16);
        std::fs::write(dir.join("brains.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(NoteBrains::load(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Rows are taken in the transcript: observing lines one at a time
    /// gives each line the rows it has in the whole episode run at once.
    #[test]
    fn observed_rows_are_the_whole_episodes_rows() {
        let lm = crate::lm::tiny_lm(5);
        let d = lm.model.config.model_dim.get();
        let b = NoteBrains::build(spec(d, &lm.name, Store::Raw));
        let mut m = NoteMemory::new(&lm, b).unwrap();
        m.begin_episode();
        m.begin_session("On day one, here.");
        let lines = ["a b c", "d e", "f g h i"];
        for l in lines { m.observe_at(l, 7).unwrap(); }
        let mut all: Vec<u32> = lm.encode("On day one, here.\n");
        let mut spans = Vec::new();
        for l in lines { let t = lm.encode(&format!("User: {l}\n")); spans.push((all.len(), all.len() + t.len())); all.extend(t); }
        let mut h = lm.token_hidden(&all, 0);
        m.brains.normalize(&mut h);
        for (i, &(a, z)) in spans.iter().enumerate() {
            let (r, n) = m.line_rows(i as u32);
            assert_eq!(n, z - a);
            let diff = r.iter().zip(&h[a * d..z * d]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "line {i}: {diff}");
            // Raw store: the entry is the rows.
            assert_eq!(m.entry(i as u32), r);
        }
        assert_eq!(m.note(1).text, "On day one, here. d e");
        assert_eq!(m.note(1).time, 7);
    }

    /// The chat backend: each user message becomes a note after the reply,
    /// and a later reply recalls from them.
    #[test]
    fn chat_observes_user_messages() {
        let lm = crate::lm::tiny_lm(5);
        let d = lm.model.config.model_dim.get();
        let mem = NoteMemory::new(&lm, NoteBrains::build(spec(d, &lm.name, Store::Iso))).unwrap();
        let mut chat = NoteChat { memory: mem, answerer: &lm, hops: 2, template: Box::new(crate::plain_template), stop: "\n".into(),
            context_len: 512, now: Box::new(|| 42) };
        let msg = |t: &str| ChatMessage { role: Role::User, content: t.into() };
        for (i, t) in ["a b", "b a a", "a a b b"].iter().enumerate() {
            let g = chat.generate(&[msg(t)], 3, true, &mut |_| {}).unwrap();
            assert!(g.prompt_tokens > 0);
            assert_eq!(chat.memory.len(), i + 1);
        }
        assert_eq!(chat.memory.note(2).text, "a a b b");
        assert_eq!(chat.memory.note(2).time, 42);
        assert_eq!(chat.memory.recall("a b", 2).len(), 2);
    }

    /// Recall picks distinct notes, ranks every candidate, and agrees with
    /// the brains' own read over the same entries; a reopened store has
    /// the same notes and recalls the same.
    #[test]
    fn recall_and_persistence() {
        let lm = crate::lm::tiny_lm(5);
        let d = lm.model.config.model_dim.get();
        let mk = || { let mut b = NoteBrains::build(spec(d, &lm.name, Store::Iso)); shake(&mut b.wstore, 0.3); shake(&mut b.rstore, 0.3); b };
        let dir = scratch("store");
        let (picks, n) = {
            let mut m = NoteMemory::open(&dir, &lm, mk()).unwrap();
            m.begin_episode();
            m.begin_session("Monday.");
            for l in ["x y", "y z w", "q r", "s t u v"] { m.observe_at(l, 1).unwrap(); }
            m.begin_episode();
            for l in ["k l", "m n"] { m.observe_at(l, 2).unwrap(); }
            assert_eq!(m.episode_notes(0), [0, 1, 2, 3]);
            assert_eq!(m.episode_notes(1), [4, 5]);
            assert_eq!(m.entry(0).len(), 2 * d, "iso: slots rows");
            let hs = m.recall_among("y z", 3, &[0, 1, 2, 3]);
            assert_eq!(hs.len(), 3);
            let mut p: Vec<usize> = hs.iter().map(|h| h.pick).collect();
            assert!(hs.iter().all(|h| h.ranked.len() == 4 && h.ranked[0].0 == h.pick));
            let (q, qn) = m.question_rows("y z");
            let es: Vec<&[f32]> = (0..4).map(|i| m.entry(i)).collect();
            assert_eq!(m.brains.read(&q, qn, &es, 3), hs, "ids 0..4 are indices 0..4");
            p.sort();
            p.dedup();
            assert_eq!(p.len(), 3);
            assert_eq!(m.recall("y z", 9).len(), 6, "hops capped at the notes there are");
            (hs, m.len())
        };
        let m = NoteMemory::open(&dir, &lm, mk()).unwrap();
        assert_eq!(m.len(), n);
        assert_eq!(m.episode(), 2, "a reopened store starts a new episode");
        assert_eq!(m.recall_among("y z", 3, &[0, 1, 2, 3]), picks);
        // Other brains are refused.
        let mut other = mk();
        shake(&mut other.rstore, 0.1);
        assert!(NoteMemory::open(&dir, &lm, other).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
