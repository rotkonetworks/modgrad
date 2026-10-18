//! E15 (ctm-lm.md §14): the whole system, end to end. The agent stores each
//! turn (entities, environment stamps, supersession by the 3B judge,
//! write-time coreference by the 3B few-shot resolver, and the turn's moment
//! taken in its live conversation). A question goes through the index
//! (`recall_current`), and the chosen turns reach the model either as text
//! notes or as moments through the trained K/V read: no memory text at all.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e15_full   (E15_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Reader SmolLM2-360M bf16; judge and resolver SmolLM3-3B bf16 (update
//!   threshold 2.0, few-shot coreference). K/V read: E11's trained
//!   read_seed0.bin. Moments after block 22.
//! - Sets: E8 dev worlds 0–7 and held-out worlds 0–7 (who / when / where
//!   with updates, aliases, namesakes).
//! - Arms (same selection for both): NOTES (the recalled turns as stamped
//!   text) and MOMENTS (their moments through the K/V read). NONE beside.
//! - Scores: 4-way calibrated (as E8) and open generation (as E12: the gold
//!   value must appear in ≤ 10 generated tokens).
//! - Bar: MOMENTS within 5 points of NOTES in every category on 4-way, on
//!   both sets; open generation reported (no bar).
//! - Predictions: 4-way passes (E11 + E8 IDENTITY+UPDATES); open generation
//!   MOMENTS ≈ 10 behind NOTES overall, Where far behind (E12).
//!
//! RESULT (2026-10-18): bar missed on held-out by 1–2 questions. 4-way
//! MOMENTS vs NOTES — dev 89.6 / 93.8 / 100 / 100 / 96.9 / 100 vs 87.5 /
//! 95.8 / 100 / 100 / 96.9 / 96.9 (within 5: yes); held-out 100 / 91.7 /
//! 100 / 100 / 93.8 / 96.9 vs 100 / 97.9 / 100 / 100 / 100 / 100 (Previous
//! and Alias −6.2: no). Open generation — moments match or beat notes on
//! values (dev Current 91.7 vs 83.3), behind on When (81 / 75 vs 98 / 100)
//! and Where (19 / 17 vs 56 / 52): time and place live only in the moment's
//! header rows and aren't said back.
//!
//! PRE-REGISTERED E16 (2026-10-18, before running; E15_STAMP=1): adds
//! MOMENTS+STAMP — the same moments through the K/V read plus, as text, only
//! the environment's stamp of each recalled turn ("Notes: (on Saturday, at the
//! gym)"), no content words. Bar: in open generation MOMENTS+STAMP within 10
//! of NOTES on When and on Where, both sets, and not more than 5 below
//! MOMENTS on any value category (Current / Previous / Alias / Lure).
//! Prediction: When and Where reach NOTES; values unchanged.
//!
//! RESULT E16 (2026-10-18): bar fails on held-out values. Open MOMENTS+STAMP
//! When / Where: dev 97.9 / 62.5 (NOTES 97.9 / 56.2), held-out 91.7 / 47.9
//! (NOTES 100 / 52.1) — fixed. Values held-out: Previous 81.2 vs MOMENTS
//! 97.9, Alias 81.2 vs 87.5 (Current 87.5 vs 85.4, Lure 100 vs 96.9); dev
//! values unchanged or better. The tag fixes time/place but pulls some value
//! answers toward it.
//!
//! PRE-REGISTERED E17 (2026-10-18, before running; E15_STAMP=2): adds
//! MOMENTS+STAMP-IF-ASKED — the stamp tag only when the question asks when
//! or where (`supersede::asks_when_where`, lexical), else moments alone.
//! Bar: E16's (open When/Where within 10 of NOTES, values within 5 of
//! MOMENTS, both sets). Prediction: passes (values are MOMENTS' by
//! construction when the cue is right; When/Where get E16's tag).
//!
//! RESULT E17 (2026-10-18): PASSES on both sets. Open MOMENTS+STAMP-IF-ASKED
//! dev 91.7 / 87.5 / 97.9 / 62.5 / 90.6 / 100 (mean 88.4; NOTES 89.6),
//! held-out 85.4 / 97.9 / 91.7 / 47.9 / 87.5 / 96.9 (mean 84.6; NOTES 88.9).
//! The memory's content comes only from the model's own states; the
//! environment's time/place travels as a tag when the question asks for it.

use std::path::PathBuf;
use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory::coref::LmCoref;
use modgrad_lm_memory::kv_read::MomentKvRead;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory_bench::moment_read::header;
use modgrad_lm_memory::supersede::{asks_past, LmUpdateJudge};
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, Timeline, DAYS, KINDS, PLACES};
use modgrad_lm_memory::{Agent, AgentConfig, AsksWhenWhere, FrozenLm, LmInputs, MomentRead, ReadPath, Recalled, StampPolicy, TextRead};

/// E16's policy: always tag.
struct Always;
impl StampPolicy for Always { fn tag(&self, _: &str) -> bool { true } }
use modgrad_memory::episode::Stamp;

fn load(name: &str, gpu: bool) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if gpu {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("E15_GPU needs --features rocm");
    }
    FrozenLm { model, tok, name: name.into() }
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn hit(text: &str, gold: &str) -> bool {
    let g = gold.to_lowercase();
    let k = g.strip_prefix("at the ").or_else(|| g.strip_prefix("at ")).unwrap_or(&g).to_string();
    text.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != 'é').any(|w| w == k)
}

fn main() {
    let gpu = std::env::var("E15_GPU").is_ok_and(|v| v == "1");
    // The 3B judge/resolver gets the GPU when asked (it's the larger model).
    let lm = load("HuggingFaceTB/SmolLM2-360M", false);
    let big = load("HuggingFaceTB/SmolLM3-3B", gpu);
    let read: MomentKvRead = bincode::deserialize::<(String, MomentKvRead)>(&std::fs::read("benchmarks/e11_kv_read/read_seed0.bin").expect("E11 read"))
        .expect("decode read").1;
    let stop = lm.encode("\n");
    let none = LmInputs::default();
    println!("E15 full system: reader SmolLM2-360M, judge + resolver SmolLM3-3B, E11 trained K/V read");
    for (set, make) in [("dev", timeline as fn(usize) -> Timeline), ("held-out", heldout_timeline)] {
        // [arm][kind] (4-way, open) per world
        let stamp_mode = std::env::var("E15_STAMP").ok().and_then(|v| v.parse::<u8>().ok()).unwrap_or(0);
        let stamp_arm = stamp_mode > 0;
        let arms: Vec<&str> = match stamp_mode {
            0 => vec!["NONE", "NOTES", "MOMENTS"],
            1 => vec!["NONE", "NOTES", "MOMENTS", "MOMENTS+STAMP"],
            _ => vec!["NONE", "NOTES", "MOMENTS", "MOMENTS+STAMP-IF-ASKED"],
        };
        let na = arms.len();
        let mut mc = vec![vec![Vec::new(); 6]; na];
        let mut open = vec![vec![Vec::new(); 6]; na];
        for w in 0..8 {
            let t = make(w);
            let dir = PathBuf::from(format!("/tmp/claude-1000/e15-{set}-w{w}"));
            let _ = std::fs::remove_dir_all(&dir);
            let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
                calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 256 };
            let mut agent = Agent::open(&dir, &lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions))
                .with_judge(Box::new(LmUpdateJudge { lm: &big, threshold: 2.0 }))
                .with_coref(Box::new(LmCoref { lm: &big, window: 4, max_candidates: 4, few_shot: true }))
                .with_moments(22);
            let mut session = usize::MAX;
            for turn in &t.turns {
                if turn.session != session { agent.begin_conversation_at(&header(turn.day, turn.place)); session = turn.session; }
                agent.observe_at(&turn.text, Stamp { time: turn.session as u64, place: PLACES[turn.place].into() });
            }
            let (mut r_mc, mut r_open, mut n) = (vec![[0usize; 6]; na], vec![[0usize; 6]; na], [0usize; 6]);
            for q in &t.questions {
                let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
                n[k] += 1;
                let got = agent.recall_current(&q.text, asks_past(&q.text));
                let notes: Vec<String> = got.iter().map(|e| { let st = agent.stamp(*e).unwrap();
                    format!("On {}, {}: {}", DAYS[st.time as usize / 2], st.place, agent.text(*e).unwrap()) }).collect();
                let rows: Vec<f32> = got.iter().flat_map(|e| agent.moment(*e).unwrap().rows.clone()).collect();
                let moments = if rows.is_empty() { none.clone() } else { LmInputs { kv_prefix: Some(Arc::new(read.prepare(&rows))), ..Default::default() } };
                let mut inputs = vec![
                    none.clone(),
                    TextRead.inputs(&lm, &Recalled { texts: notes, ..Default::default() }),
                    moments.clone(),
                ];
                if stamp_arm {
                    // The library read path (E16: always tag; E17: only when asked).
                    let policy: Box<dyn StampPolicy> = if stamp_mode == 1 { Box::new(Always) } else { Box::new(AsksWhenWhere) };
                    let mr = MomentRead { read: read.clone(), stamps: policy,
                        label: Box::new(|st: &Stamp| format!("on {}, {}", DAYS[st.time as usize / 2], st.place)) };
                    inputs.push(mr.inputs_for(&lm, &agent.recalled(&got), &q.text));
                }
                let prior = scores(&lm, &none, &q.text, &q.candidates);
                let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
                for (a, inp) in inputs.iter().enumerate() {
                    let s = scores(&lm, inp, &q.text, &q.candidates);
                    let cal: Vec<f32> = s.iter().zip(&prior).map(|(x, y)| x - y).collect();
                    r_mc[a][k] += if a == 0 { (argmax(&s) == 0) as usize } else { (argmax(&cal) == 0) as usize };
                    r_open[a][k] += hit(&lm.generate(&prompt, inp, 10, &stop), &q.candidates[0]) as usize;
                }
            }
            for a in 0..na { for k in 0..6 {
                mc[a][k].push(r_mc[a][k] as f32 / n[k] as f32);
                open[a][k].push(r_open[a][k] as f32 / n[k] as f32);
            } }
            eprintln!("{set} world {w}: 4-way {:?} | open {:?}", r_mc, r_open);
        }
        let mean = |v: &Vec<f32>| 100.0 * v.iter().sum::<f32>() / v.len() as f32;
        println!("{set}: {}", KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join(" / "));
        for (label, table) in [("4-way", &mc), ("open", &open)] {
            for (a, name) in arms.iter().enumerate() {
                let m: Vec<String> = table[a].iter().map(|v| format!("{:5.1}", mean(v))).collect();
                println!("  {label:5} {name:8} {}", m.join(" "));
            }
        }
        let ok = (0..6).all(|k| mean(&mc[2][k]) >= mean(&mc[1][k]) - 5.0);
        println!("  MOMENTS within 5 of NOTES (4-way, every category): {}", if ok { "YES" } else { "NO" });
        if stamp_arm {
            let when_where = [2usize, 3].iter().all(|&k| mean(&open[3][k]) >= mean(&open[1][k]) - 10.0);
            let values = [0usize, 1, 4, 5].iter().all(|&k| mean(&open[3][k]) >= mean(&open[2][k]) - 5.0);
            println!("  E1{}: When/Where within 10 of NOTES (open): {} | values within 5 of MOMENTS (open): {}", if stamp_mode == 1 { 6 } else { 7 }, when_where, values);
        }
    }
}
