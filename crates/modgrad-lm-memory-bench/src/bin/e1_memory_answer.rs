//! E1: the notes pipeline end to end (modgrad_lm_memory::notes). An LM
//! reads a conversation, the brain writes its own note per line, and at
//! question time chases through the notes (snap + visited set) and an
//! answering LM answers from what it picked. C26 asked the same of C25's
//! recallers on 128 questions, too few to separate them (GOLD 74.2 MC,
//! BM25 58.6, best brain 59.8); here C28's held-out [new] 512.
//!   E1_BRAIN=<ckpt> [E1_BRAIN_K1=<ckpt>] MODGRAD_BACKEND=cpu \
//!   cargo run --release -p modgrad-lm-memory-bench --bin e1_memory_answer
//!
//! Data: E1_DATA (benchmarks/c25_twohop_more), its JSON files sorted, the
//! last E1_HELD (64) episodes: C28's [new] split exactly (C25's reader:
//! a question dropped if its hop 1 or hop 2 line is unresolved or they are
//! the same line). The checkpoint records how many extra episodes it was
//! trained beside; a data dir with another count is refused (the held-out
//! set would be other episodes) unless E1_ALLOW_DATA_MISMATCH=1.
//!
//! Per episode, the notes come from `NoteMemory::observe`, line by line in
//! the episode's transcript ("On <day>, <place>." per session, "User:
//! <line>" per line), through the checkpoint's tap (SmolLM2-360M block 22)
//! and writer. Per question, arms (each a list of line texts before
//! "User: <q>\nAssistant:", C26's prompt):
//! - NONE: no notes.
//! - FULL: every line of the episode, in order (the context-window ceiling).
//! - BM25: BM25's top 2 lines (the question as query, over the episode).
//! - BRAIN: the chase's picks, hop 1 then hop 2 (hop 2 read at the
//!   checkpoint's read K, hop 1 masked).
//! - BRAIN-T1: the same reader's tick-1 ranking, top 2. Not C28's K1 arm:
//!   a CHAINN reader's tick 1 is trained on hop 1 only.
//! - BRAIN-K1 (only with E1_BRAIN_K1): a C28 K1-arm checkpoint (its own
//!   writer and reader, trained to point at hop 2 at tick 1), top 2.
//! - GOLD: the hop-1 and hop-2 lines.
//! Metrics per arm: recall@2 of {hop 1, hop 2} (both, and each), multiple
//! choice (C26b: the answer and its 3 distractors scored as the reply, mean
//! log-prob per token; right if the answer scores highest; chance 25), and
//! open generation (greedy, E1_GEN (24) tokens, right if the gold answer is
//! a substring, lowercased; C26b saw 12 tokens score format, not reading).
//! Answering LM: E1_LM, by default SmolLM2-360M-Instruct if it is in the
//! HF cache, else SmolLM3-3B (C26's reader).
//! E1_ANSWER_CACHE=<file>: answers shared across runs (the brain-free arms
//! are answered once over the four seeds; run seed 0 first).
//! E1_N: the first N questions only. E1_DUMP=<path>: one JSON line per
//! question (picks with scores, MC scores, generations) for the obs debugger.
//! E1_PARITY=<C25 cache> (E1_PARITY_DATA, default benchmarks/c24_twohop;
//! E1_PARITY_N episodes, default 1): observe those episodes' lines and
//! compare the rows with C25's cache (the rows the brains were trained
//! on), then stop.
//!
//! Data dir: the branch tracks 48 of benchmarks/c25_twohop_more's batch
//! files (384 episodes); C28's extra cache (twohop_big_rows.bin) is 1920
//! episodes = the main checkout's 240 files. A real run needs those 240.
//!
//! Smoke (2026-10-30, CPU, 2 threads, smoke-trained 150-step brains, the
//! branch's 48 files with E1_ALLOW_DATA_MISMATCH): plumbing only. Observe
//! 0.84 s per line (the transcript re-run per line); recall 0.13 s per
//! question; answering all 7 arms (identical line lists answered once)
//! 34 s per question with SmolLM2-360M, 311 s with SmolLM3-3B. So the
//! [new] 512 on the 3B is ~44 h on this CPU per brain seed: GPU or bkk07.
//! E1_PARITY on C24 episode 0: rows within 1.6e-5 of C25's cache.
//!
//! PRE-REGISTERED E1 (2026-10-30; approved by the user as drafted, before
//! any brain checkpoint was trained or any arm answered):
//! - Brains: four C28g arm-A checkpoints (iso, CHAINN, snap entry, visited,
//!   7500 steps, seeds 0–3, C28_SAVE), read K4; BRAIN-K1 from the same
//!   runs' K1 arm if trained alongside. Answering LM SmolLM3-3B (C26b's, so
//!   C26b's GOLD 74.2 / BM25 58.6 are the reference points), [new] 512.
//! - Sanity (must hold or the run is void): BRAIN's "pick 2 = hop 2"
//!   (printed line, not hop2@2) equals the checkpoint's own C28 eval (snap
//!   hop 2 @1 at K4, visited) within 1 point; GOLD MC ≥ 70 (C26b's READER
//!   OK bar). FULL vs GOLD is reported, not a sanity bar.
//! - C26b's numbers are not like-for-like: [orig] 128, BM25 top 5 over a
//!   3-episode pool; here [new] 512 (the lexicographically last 64
//!   episodes: batch_92..batch_99, as c25 sorts), top 2 within one episode.
//! - Primary, NOTES PAY IN ANSWERS: BRAIN MC (four-seed mean) ≥ BM25 MC + 5,
//!   and ≥ 3 of 4 seeds clear it alone (C28c's rule).
//! - Secondary (reported, no bar unless the user sets one): BRAIN vs
//!   BRAIN-T1 (does the second hop pay in answers), BRAIN vs BRAIN-K1, open
//!   generation, recall@2 both, the gap to GOLD and to FULL.
//! - Paired statistics: per question, BRAIN right and BM25 wrong vs the
//!   reverse (McNemar), so 512 questions separate a 5-point gap (C26's
//!   128 could not: SD ≈ 4.4 per arm).
//! - Predictions (fixed): BRAIN MC ≈ BM25 + 3 (NO,
//!   borderline): at K4 C28 iso CHAIN hard-own reached hop 2 ~67% where
//!   BM25's top 2 hold it ~55% (C25), but MC with one line of the pair
//!   already beats chance by a lot, so recall gains shrink in answers.
//!   GOLD ≈ 75, FULL ≈ 72 (the 3B reads 15 lines nearly as well as 2),
//!   NONE ≈ 31.
//! - FULL is the ceiling, not a rival: ~15 lines fit any context, so the
//!   win condition is BRAIN vs BM25 at equal tokens (2 lines). Memory that
//!   beats the context window is E2's question (histories that don't fit).
//! - Run: bkk07, checkpoints from run_v1.sh (c28_episodic_write, C28_SAVE,
//!   arm-A recipe, seeds 0–3), E1_LM=SmolLM3-3B, E1_ANSWER_CACHE shared
//!   (seed 0 first). The BRAIN-K1 arm is not run (no K1 checkpoints).
//!
//! RESULT E1 (2026-10-31; result_e1_seed*, dump_e1_seed*; bkk07): VOID by
//! the pre-registered sanity rule: GOLD MC 67.8 < 70 (GOLD is seed-free, so
//! all four seeds fail it). The brain sanity holds exactly: pick 2 = hop 2
//! 68.8 / 68.6 / 67.2 / 55.9 against the checkpoints' C28 68.8 / 68.6 /
//! 67.2 / 55.9. The bar is not moved after the fact; what follows is
//! descriptive, not a confirmed verdict.
//!   MC: NONE 29.7, BM25 47.3, FULL 52.0, GOLD 67.8 (seed-free).
//!   BRAIN 54.7 / 55.3 / 52.5 / 48.8 → 52.8; − BM25 +7.4 / +8.0 / +5.2 /
//!     +1.5 → +5.5, 3/4 over +5 (the primary would read YES; predicted +3).
//!   McNemar BRAIN-only vs BM25-only right: 101/63 (p 0.004), 101/60
//!     (0.002), 91/64 (0.04), 83/75 (0.58). Episode-clustered 95% CI of
//!     the difference: 2.7..12.3, 3.3..12.7, 1.0..10.0, −3.5..6.8.
//!   BRAIN-T1 (top 2 after tick 1) 28.1 / 26.6 / 25.8 / 32.4: under NONE;
//!     the second hop is where all of BRAIN's gain comes from.
//!   BRAIN vs FULL (the whole ~12-line episode): +2.7 / +3.3 / +0.5 /
//!     −3.2, none significant (p 0.22–0.88). FULL is 15.8 under GOLD (116
//!     vs 35 discordant, p < 1e-10): the 3B is distracted by the episode's
//!     other lines, so FULL was no ceiling (predicted 72).
//!   Open generation (24 tokens, substring): BM25 34.4, BRAIN 44.5 / 46.5 /
//!     44.5 / 40.0, FULL 55.3, GOLD 60.4.
//!   Where BRAIN is wrong (232 / 229 / 243 / 262): hop 2 not picked 111 /
//!     116 / 127 / 149; both lines picked and still wrong 98 / 100 / 95 /
//!     87. Given both lines, any arm scores ~67–71, GOLD's level: the 3B
//!     reader caps the system near 68, and retrieval is about half the
//!     remaining loss. Seed 3 is C28g's weak reader (55.9) and the one
//!     seed with no gain.
//! A rerun that counts needs a reader bar calibrated on [new] (GOLD here is
//! 67.8, not C26b's 74.2) set before running, or a stronger answering LM.

use std::collections::HashMap;
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::notes::{answer_from, choose, NoteBrains, NoteMemory};
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::locomo::Bm25;

struct Question { text: String, answer: String, choices: Vec<String>, hop1: usize, hop2: usize }
/// An episode: sessions (header, lines), its questions (hops index lines in order).
struct Episode { sessions: Vec<(String, Vec<String>)>, qs: Vec<Question> }

/// C25's reader of the generated episodes (`c25_two_hop::read`), text only.
fn read_dir(dir: &str) -> Vec<Episode> {
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir}: {e}")).filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        for e in raw["structured_output"]["episodes"].as_array().unwrap() {
            let mut index = HashMap::new();
            let mut sessions = Vec::new();
            let mut n = 0usize;
            for (si, s) in e["sessions"].as_array().unwrap().iter().enumerate() {
                let head = format!("On {}, {}.", s["day"].as_str().unwrap(), s["place"].as_str().unwrap());
                let mut lines = Vec::new();
                for (li, l) in s["lines"].as_array().unwrap().iter().enumerate() {
                    index.insert((si, li), n);
                    n += 1;
                    lines.push(l["text"].as_str().unwrap().to_string());
                }
                sessions.push((head, lines));
            }
            let at = |v: &serde_json::Value| -> Option<usize> { index.get(&(v["session"].as_u64()? as usize, v["line"].as_u64()? as usize)).copied() };
            let qs = e["questions"].as_array().unwrap().iter().filter_map(|q| {
                let (hop1, hop2) = (at(&q["hop1"])?, at(&q["hop2"])?);
                if hop1 == hop2 { return None; }
                let text = q["text"].as_str()?.to_string();
                let answer = q["answer"].as_str()?.trim().to_string();
                let choices = std::iter::once(&q["answer"]).chain(q["distractors"].as_array()?).map(|x| x.as_str().unwrap().trim().to_string()).collect();
                Some(Question { text, answer, choices, hop1, hop2 })
            }).collect();
            out.push(Episode { sessions, qs });
        }
    }
    out
}

fn load_lm(name: &str) -> FrozenLm {
    let snap = hf_cache_snapshot(name).unwrap_or_else(|| panic!("{name} is not in the HF cache"));
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() }
}

/// Observe an episode into `mem` (a new episode); its note ids, line order.
fn observe(mem: &mut NoteMemory, ep: &Episode) -> Vec<u32> {
    mem.begin_episode();
    let mut ids = Vec::new();
    for (si, (head, lines)) in ep.sessions.iter().enumerate() {
        mem.begin_session(head);
        for l in lines { ids.push(mem.observe_at(l, si as u64).expect("observe")); }
    }
    ids
}

fn main() {
    let env = |k: &str, v: &str| std::env::var(k).unwrap_or_else(|_| v.to_string());
    let brain_dir = std::env::var("E1_BRAIN").expect("E1_BRAIN: a notes checkpoint (c28_episodic_write C28_SAVE)");
    let brains = NoteBrains::load(std::path::Path::new(&brain_dir)).unwrap_or_else(|e| panic!("{brain_dir}: {e}"));
    let t0 = Instant::now();
    let tap = load_lm(&brains.spec.model);
    eprintln!("tap {} loaded in {:.1}s", tap.name, t0.elapsed().as_secs_f32());

    if let Ok(cache) = std::env::var("E1_PARITY") { return parity(&tap, brains, &cache); }

    let k1 = std::env::var("E1_BRAIN_K1").ok().map(|d| {
        let b = NoteBrains::load(std::path::Path::new(&d)).unwrap_or_else(|e| panic!("{d}: {e}"));
        assert!(b.spec.mu == brains.spec.mu && b.spec.rms == brains.spec.rms && b.spec.model == brains.spec.model && b.spec.layer == brains.spec.layer,
            "E1_BRAIN_K1 normalises rows differently from E1_BRAIN (another tap or training data)");
        b
    });
    let instruct = "HuggingFaceTB/SmolLM2-360M-Instruct";
    let lm_name = std::env::var("E1_LM").unwrap_or_else(|_| if hf_cache_snapshot(instruct).is_some() { instruct.into() } else { "HuggingFaceTB/SmolLM3-3B".into() });
    let own_answerer = (lm_name != tap.name).then(|| load_lm(&lm_name));
    let answerer: &FrozenLm = own_answerer.as_ref().unwrap_or(&tap);

    let data = env("E1_DATA", "benchmarks/c25_twohop_more");
    let all = read_dir(&data);
    let held_n: usize = env("E1_HELD", "64").parse().unwrap();
    let want = brains.spec.provenance.get("extra_episodes").and_then(|v| v.as_u64());
    if want.is_some_and(|w| w as usize != all.len()) {
        let msg = format!("{data} has {} episodes; the checkpoint's extra set had {}: the held-out {held_n} would be other episodes", all.len(), want.unwrap());
        if std::env::var("E1_ALLOW_DATA_MISMATCH").is_ok() { eprintln!("WARNING: {msg}"); } else { panic!("{msg} (E1_ALLOW_DATA_MISMATCH=1 to run anyway)"); }
    }
    let held = &all[all.len() - held_n..];
    let n_max: usize = env("E1_N", "100000").parse().unwrap();
    let gen_toks: usize = env("E1_GEN", "24").parse().unwrap();
    let mut arms: Vec<&str> = vec!["NONE", "FULL", "BM25", "BRAIN", "BRAIN-T1"];
    if k1.is_some() { arms.push("BRAIN-K1"); }
    arms.push("GOLD");
    println!("E1 notes → answers; tap {} block {} ({brain_dir}, read K{}); answering LM {}; {data}: last {held_n} of {} episodes, {} questions{}",
        tap.name, brains.spec.layer, brains.spec.read_k, answerer.name, all.len(), held.iter().map(|e| e.qs.len()).sum::<usize>(),
        if n_max < 100000 { format!(", first {n_max}") } else { String::new() });

    let read_k = brains.spec.read_k;
    let mut mem = NoteMemory::new(&tap, brains).expect("tap matches the brains");
    let mut dump = String::new();
    // E1_ANSWER_CACHE=<file>: answers keyed by (answering LM, question,
    // gen tokens, line list), appended as computed and read back at start,
    // so arms that don't depend on the brain (NONE, FULL, BM25, GOLD) are
    // answered once across seeds. The answering LM is deterministic.
    let cache_path = std::env::var("E1_ANSWER_CACHE").ok();
    let mut cache: HashMap<String, (Vec<f32>, String)> = HashMap::new();
    if let Some(Ok(text)) = cache_path.as_ref().map(std::fs::read_to_string) {
        for l in text.lines() {
            if let Ok((k, v)) = serde_json::from_str::<(String, (Vec<f32>, String))>(l) { cache.insert(k, v); }
        }
    }
    let mut cache_out = cache_path.as_ref().map(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).expect("answer cache"));
    let n_cached = cache.len();
    // Per arm: (hop1 in picks, hop2 in picks, both, MC right, open right).
    let mut tally: Vec<[usize; 5]> = vec![[0; 5]; arms.len()];
    // BRAIN's picks by position (C28's own metric: pick 2 = hop 2 is its
    // snap hop 2 @1 at the read K, visited mask on).
    let (mut p1_hop1, mut p2_hop2) = (0usize, 0usize);
    let (mut nq, mut t_obs, mut t_rec, mut t_ans, mut n_obs) = (0usize, 0.0f64, 0.0f64, 0.0f64, 0usize);
    'eps: for (ei, ep) in held.iter().enumerate() {
        if ep.qs.is_empty() { continue; }
        if nq >= n_max { break; }
        let t = Instant::now();
        let ids = observe(&mut mem, ep);
        t_obs += t.elapsed().as_secs_f64();
        n_obs += ids.len();
        let texts = mem.texts(&ids.iter().map(|&i| i as usize).collect::<Vec<_>>());
        let bm = Bm25::new(&texts);
        // The K1 checkpoint's own entries for these lines (its writer).
        let k1_entries: Option<Vec<Vec<f32>>> = k1.as_ref().map(|b| ids.iter().map(|&i| { let (r, n) = mem.line_rows(i); b.write(r, n) }).collect());
        for (qi, q) in ep.qs.iter().enumerate() {
            if nq >= n_max { break 'eps; }
            let t = Instant::now();
            let (qr, qn) = mem.question_rows(&q.text);
            let hops = mem.recall_rows(&qr, qn, 2, &ids);
            // Note ids → line indices within the episode.
            let line = |id: usize| ids.iter().position(|&x| x as usize == id).unwrap();
            let brain: Vec<usize> = hops.iter().map(|h| line(h.pick)).collect();
            let t1: Vec<usize> = hops[0].ranked.iter().take(2).map(|&(id, _)| line(id)).collect();
            let k1_top: Option<Vec<usize>> = k1.as_ref().zip(k1_entries.as_ref()).map(|(b, es)| {
                let refs: Vec<&[f32]> = es.iter().map(|v| v.as_slice()).collect();
                b.read(&qr, qn, &refs, 1)[0].ranked.iter().take(2).map(|&(j, _)| j).collect()
            });
            t_rec += t.elapsed().as_secs_f64();
            p1_hop1 += (brain[0] == q.hop1) as usize;
            p2_hop2 += (brain.get(1) == Some(&q.hop2)) as usize;
            let picks: Vec<(&str, Vec<usize>)> = arms.iter().map(|&a| (a, match a {
                "NONE" => vec![],
                "FULL" => (0..texts.len()).collect(),
                "BM25" => bm.rank(&q.text).into_iter().take(2).collect(),
                "BRAIN" => brain.clone(),
                "BRAIN-T1" => t1.clone(),
                "BRAIN-K1" => k1_top.clone().unwrap(),
                "GOLD" => vec![q.hop1, q.hop2],
                _ => unreachable!(),
            })).collect();
            let t = Instant::now();
            let mut row = serde_json::json!({"episode": ei, "q": qi, "question": q.text, "answer": q.answer, "choices": q.choices,
                "hop1": q.hop1, "hop2": q.hop2, "lines": texts,
                "brain_hops": hops.iter().map(|h| serde_json::json!({"pick": line(h.pick), "ranked": h.ranked.iter().map(|&(id, s)| (line(id), s)).collect::<Vec<_>>()})).collect::<Vec<_>>()});
            // Arms that hand over the same lines in the same order get the same answer.
            let mut memo: HashMap<Vec<usize>, (Vec<f32>, String)> = HashMap::new();
            for (ai, (arm, p)) in picks.iter().enumerate() {
                let notes: Vec<String> = p.iter().map(|&i| texts[i].clone()).collect();
                let (h1, h2) = (p.contains(&q.hop1), p.contains(&q.hop2));
                let key = format!("{}|{ei}|{qi}|{gen_toks}|{p:?}", answerer.name);
                let (sc, g) = memo.entry(p.clone()).or_insert_with(|| {
                    if let Some(v) = cache.get(&key) { return v.clone(); }
                    let v = (choose(answerer, &notes, &q.text, &q.choices), answer_from(answerer, &notes, &q.text, gen_toks));
                    if let Some(f) = cache_out.as_mut() {
                        use std::io::Write;
                        writeln!(f, "{}", serde_json::to_string(&(&key, &v)).unwrap()).expect("answer cache write");
                    }
                    v
                }).clone();
                let mc = (1..sc.len()).all(|i| sc[0] > sc[i]);
                let open = g.to_lowercase().contains(&q.answer.to_lowercase());
                for (x, v) in tally[ai].iter_mut().zip([h1, h2, h1 && h2, mc, open]) { *x += v as usize; }
                row[*arm] = serde_json::json!({"picks": p, "mc": sc, "mc_right": mc, "gen": g, "gen_right": open});
            }
            t_ans += t.elapsed().as_secs_f64();
            nq += 1;
            dump.push_str(&format!("{row}\n"));
        }
    }
    let pc = |x: usize| 100.0 * x as f64 / nq.max(1) as f64;
    if cache_path.is_some() { println!("answer cache: {n_cached} entries at start"); }
    println!("{nq} questions; per question on CPU: recall {:.2}s, answering ({} arms) {:.1}s; observe {:.2}s per line ({n_obs} lines)",
        t_rec / nq.max(1) as f64, arms.len(), t_ans / nq.max(1) as f64, t_obs / n_obs.max(1) as f64);
    println!("{:9} {:>7} {:>7} {:>7} {:>7} {:>7}", "arm", "hop1@2", "hop2@2", "both@2", "MC", "open");
    for (arm, t) in arms.iter().zip(&tally) {
        println!("{arm:9} {:7.1} {:7.1} {:7.1} {:7.1} {:7.1}", pc(t[0]), pc(t[1]), pc(t[2]), pc(t[3]), pc(t[4]));
    }
    println!("BRAIN by position: pick 1 = hop 1 {:.1}, pick 2 = hop 2 {:.1} (compare the checkpoint's C28 snap hop 2 @1 at K{})", pc(p1_hop1), pc(p2_hop2), read_k);
    if let Ok(path) = std::env::var("E1_DUMP") { std::fs::write(&path, dump).unwrap(); println!("dump: {path}"); }
}

/// E1_PARITY: the notes' rows against C25's cache of the same episodes.
fn parity(tap: &FrozenLm, brains: NoteBrains, cache: &str) {
    type Raw = Vec<(Vec<(String, Vec<f32>, usize)>, Vec<(String, Vec<f32>, usize, usize, usize)>)>;
    let raw: Raw = bincode::deserialize(&std::fs::read(cache).expect("read cache")).expect("decode cache");
    let eps = read_dir(&std::env::var("E1_PARITY_DATA").unwrap_or_else(|_| "benchmarks/c24_twohop".into()));
    assert_eq!(eps.len(), raw.len(), "the parity data dir is not the cache's");
    let n: usize = std::env::var("E1_PARITY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut mem = NoteMemory::new(tap, brains).expect("tap");
    let (mut worst, mut scale, mut lines, mut text_ok, mut qworst) = (0.0f32, 0.0f32, 0usize, 0usize, 0.0f32);
    for (ep, (cl, cq)) in eps.iter().zip(&raw).take(n) {
        let t = Instant::now();
        let ids = observe(&mut mem, ep);
        eprintln!("observed {} lines in {:.1}s", ids.len(), t.elapsed().as_secs_f32());
        assert_eq!(ids.len(), cl.len());
        for (&id, (text, rows, rn)) in ids.iter().zip(cl) {
            let (r, n) = mem.line_rows(id);
            assert_eq!(n, *rn, "token count");
            let mut want = rows.clone();
            mem.brains.normalize(&mut want);
            worst = worst.max(r.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
            scale = scale.max(want.iter().fold(0.0f32, |m, x| m.max(x.abs())));
            text_ok += (mem.note(id).text == *text) as usize;
            lines += 1;
        }
        for (q, (text, rows, rn, _, _)) in ep.qs.iter().zip(cq) {
            assert_eq!(&q.text, text);
            let (r, n) = mem.question_rows(&q.text);
            assert_eq!(n, *rn);
            let mut want = rows.clone();
            mem.brains.normalize(&mut want);
            qworst = qworst.max(r.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
        }
    }
    println!("parity over {n} episode(s), {lines} lines: max |row diff| {worst:.2e} (normalised rows reach {scale:.1}); questions {qworst:.2e}; note text = cache text {text_ok}/{lines}");
}
