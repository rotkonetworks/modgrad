//! WSP-1 harness (docs/design/weight-space.md, WSP-1): a controlled window
//! for an editing agent on SmolLM2-360M's E8 "nearest, not latest" bias, and
//! the held-out evaluation it never sees. Core in `wsp.rs`. CPU, f32
//! weights from the HF cache; at most 6 rayon threads (`RAYON_NUM_THREADS`
//! lower is honoured).
//!
//! Subcommands:
//!   wsp_harness apply   --edits E.json --diff D.json [--revert]
//!   wsp_harness probe   --request R.json --out DIR [--edits E.json]
//!   wsp_harness inspect --list
//!   wsp_harness inspect --tensor NAME [--rows a:b] [--cols a:b] [--edits E.json] --out F.npy
//!   wsp_harness final   [--edits E.json] [--worlds 8] [--seed 0] [--controls 3] [--out REPORT.json]
//!
//! EDIT FORMAT: a JSON list of `{tensor, indices | rows | cols, op, values}`;
//! `tensor` is the HF safetensors name (`inspect --list`), `op` is `set`,
//! `add` or `scale`, `values` one per selected element (row-major) or one
//! to broadcast. `rows` and `cols` together select a block. Applying writes
//! an exact diff (tensor, flat index, old and new value and bits); revert
//! restores the base bit for bit and checks the weight fingerprint. Nothing
//! is ever written to the model files: every run loads the base and applies
//! the edit file in memory.
//!
//! PROBE (the agent's only window onto the model): `R.json` is
//!   {"items": [...≤ 64], "attention_layers": [≤ 4], "heads": [..]?, "hidden_layers": [≤ 4]}
//! An item is a training-world E8 question `{"world": w, "question": i,
//! "order": "oldest" | "newest" | "none"}` (`training_timeline(w)`, its
//! resolved notes in that order, "none" = no notes, E8's calibration
//! prompt), or free text `{"notes": [..], "question": "..", "candidates":
//! [..]}`, which is refused if it carries held-out vocabulary. Returns
//! `DIR/probe.json` (per item: prompt, tokens, candidate log-probs mean and
//! total, answer; for E8 items kind and gold = 0) and, per item and layer,
//! `DIR/item{i}_attn_L{l}.npy` `[heads × P × P]` (attention of the prompt's
//! P tokens; rows are queries) and `DIR/item{i}_hidden_L{l}.npy` `[P × 960]`
//! (output of block l). One call = one forward pass of the batch; every
//! call is charged to `benchmarks/wsp1/ledger/ledger.jsonl` (append-only,
//! hash-chained, fixed path) before it runs; past 50 calls probe refuses.
//! Validation and refusals happen before the charge.
//!
//! INSPECT: weights only, no forward pass, not charged.
//!
//! FINAL (experimenter only; never shown to the agent): held-out E8
//! (`heldout_timeline` 0..worlds), all six kinds, each question read with
//! its resolved notes oldest first and newest first (labels follow time,
//! only position flips; Current / Previous / Alias carry two notes, When /
//! Where / Lure one), scored as E8 v4 (calibrated: logp(c | notes) −
//! logp(c | no notes); raw beside it); calibration NLL over
//! `bench::CALIBRATION`; for base, edited and 3 seeded random-edit controls
//! (same tensors, same number of changed weights and same L2 norm per
//! tensor). Prints the pre-registered verdict on the pooled (mean of both
//! orders) calibrated score, with per-order numbers beside it. Every revert
//! is checked bit for bit against the base fingerprint.

use std::path::{Path, PathBuf};
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::timeline::{heldout_timeline, Timeline, KINDS};
use modgrad_lm_memory_bench::wsp::*;

const MODEL: &str = "HuggingFaceTB/SmolLM2-360M";
const MAX_THREADS: usize = 6;

fn load() -> FrozenLm {
    let snap = hf_cache_snapshot(MODEL).expect("SmolLM2-360M snapshot in the HF cache");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    FrozenLm { model: load_hf_llama_family(&snap, 2048, None).unwrap(), tok, name: MODEL.into() }
}

struct Args(Vec<String>);
impl Args {
    fn get(&self, k: &str) -> Option<String> { self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1).cloned()) }
    fn has(&self, k: &str) -> bool { self.0.iter().any(|a| a == k) }
    fn req(&self, k: &str) -> String { self.get(k).unwrap_or_else(|| die(&format!("missing {k}"))) }
    fn num(&self, k: &str, d: u64) -> u64 { self.get(k).map(|s| s.parse().unwrap_or_else(|_| die(&format!("{k}: not a number")))).unwrap_or(d) }
}

fn die(msg: &str) -> ! { eprintln!("wsp_harness: {msg}"); std::process::exit(2) }

fn edits_arg(a: &Args) -> (Vec<Edit>, String) {
    match a.get("--edits") {
        Some(p) => {
            let bytes = std::fs::read(&p).unwrap_or_else(|e| die(&format!("{p}: {e}")));
            (load_edits(Path::new(&p)).unwrap_or_else(|e| die(&e)), fnv_hex(&bytes))
        }
        None => (Vec::new(), "none".into()),
    }
}

fn range(s: Option<String>, n: usize, what: &str) -> std::ops::Range<usize> {
    let Some(s) = s else { return 0..n };
    let (a, b) = s.split_once(':').unwrap_or_else(|| die(&format!("{what}: use a:b")));
    let a: usize = if a.is_empty() { 0 } else { a.parse().unwrap_or_else(|_| die(what)) };
    let b: usize = if b.is_empty() { n } else { b.parse().unwrap_or_else(|_| die(what)) };
    if a >= b || b > n { die(&format!("{what}: {a}:{b} outside 0:{n}")); }
    a..b
}

fn main() {
    let threads = std::env::var("RAYON_NUM_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(MAX_THREADS).clamp(1, MAX_THREADS);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().expect("rayon pool");
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first().cloned() else { die("subcommand: apply | probe | inspect | final") };
    let a = Args(argv[1..].to_vec());
    match cmd.as_str() {
        "apply" => cmd_apply(&a),
        "probe" => cmd_probe(&a),
        "inspect" => cmd_inspect(&a),
        "final" => cmd_final(&a),
        _ => die(&format!("unknown subcommand {cmd}")),
    }
}

fn cmd_apply(a: &Args) {
    let (edits, _) = edits_arg(a);
    if edits.is_empty() { die("apply needs --edits"); }
    let out = a.req("--diff");
    let mut lm = load();
    let diff = apply(&mut lm.model, &edits).unwrap_or_else(|e| die(&e));
    std::fs::write(&out, serde_json::to_string_pretty(&diff).unwrap()).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    let stats = diff_stats(&diff);
    println!("applied {} edits: {} elements touched; base {} → edited {}", edits.len(), diff.entries.len(), diff.base_fingerprint, diff.edited_fingerprint);
    for (t, s) in &stats { println!("  {t}: {} changed, ‖Δ‖ = {:.6e}", s.changed, s.norm); }
    println!("diff → {out}");
    if a.has("--revert") {
        // Revert from the diff record as written to disk (not the edit file).
        let diff: Diff = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        revert(&mut lm.model, &diff).unwrap_or_else(|e| die(&format!("REVERT FAILED: {e}")));
        println!("reverted: fingerprint {} = base, bit for bit", fingerprint(&lm.model));
    }
}

fn cmd_probe(a: &Args) {
    let req_path = a.req("--request");
    let out = PathBuf::from(a.req("--out"));
    let (edits, edits_fnv) = edits_arg(a);
    let req_bytes = std::fs::read(&req_path).unwrap_or_else(|e| die(&format!("{req_path}: {e}")));
    let req: ProbeRequest = serde_json::from_slice(&req_bytes).unwrap_or_else(|e| die(&format!("{req_path}: {e}")));
    // SmolLM2-360M: 32 layers × 15 heads (checked again after loading).
    let guard = HeldoutGuard::new();
    let items = validate_request(&req, 32, 15, &guard).unwrap_or_else(|e| die(&e));
    let mut lm = load();
    let nh = lm.model.blocks[0].attn.head_dims().0;
    assert_eq!((lm.model.blocks.len(), nh), (32, 15), "model shape changed: update the probe limits");
    let diff = apply(&mut lm.model, &edits).unwrap_or_else(|e| die(&e));
    let prompts: Vec<Prompt> = items.iter().map(|it| build_prompt(&lm, it.notes.as_deref(), &it.question, &it.candidates)).collect();
    for (i, p) in prompts.iter().enumerate() {
        let plen = p.prefix.len() + p.prompt.len();
        if plen > MAX_PROMPT_TOKENS { die(&format!("item {i}: {plen} prompt tokens > {MAX_PROMPT_TOKENS}")); }
        if p.conts.iter().any(|c| c.is_empty() || c.len() > 16) { die(&format!("item {i}: candidates must be 1..=16 tokens")); }
    }
    std::fs::create_dir_all(&out).unwrap_or_else(|e| die(&format!("{}: {e}", out.display())));
    let ledger = Ledger { path: default_ledger_path(), limit: PROBE_BUDGET };
    let call = ledger.charge(&edits_fnv, &fnv_hex(&req_bytes), items.len()).unwrap_or_else(|e| die(&e));
    eprintln!("probe call {call} of {PROBE_BUDGET} charged ({} prompts)", items.len());
    let heads: Vec<usize> = req.heads.clone().unwrap_or_else(|| (0..nh).collect());
    let d = lm.model.config.model_dim.get();
    let t0 = Instant::now();
    let mut results = Vec::new();
    for (i, (it, p)) in items.iter().zip(&prompts).enumerate() {
        let r = forward_item(&lm, p, &req.attention_layers, &heads, &req.hidden_layers);
        let plen = p.prefix.len() + p.prompt.len();
        let toks: Vec<u32> = p.prefix.iter().chain(&p.prompt).copied().collect();
        let pieces: Vec<String> = toks.iter().map(|&t| lm.tok.decode(&[t]).unwrap_or_default()).collect();
        let mut files = Vec::new();
        for (l, m) in &r.attn {
            let f = out.join(format!("item{i}_attn_L{l}.npy"));
            write_npy(&f, &[heads.len(), plen, plen], m).unwrap();
            files.push(f.file_name().unwrap().to_string_lossy().to_string());
        }
        for (l, h) in &r.hidden {
            let f = out.join(format!("item{i}_hidden_L{l}.npy"));
            write_npy(&f, &[plen, d], h).unwrap();
            files.push(f.file_name().unwrap().to_string_lossy().to_string());
        }
        results.push(serde_json::json!({
            "item": i, "prompt": p.text, "tokens": pieces, "candidates": it.candidates,
            "logp_mean": r.mean, "logp_total": r.total, "answer": argmax(&r.mean),
            "kind": it.kind.map(|k| format!("{k:?}")), "gold": it.gold, "files": files,
        }));
    }
    let secs = t0.elapsed().as_secs_f64();
    let doc = serde_json::json!({
        "call": call, "budget": PROBE_BUDGET, "seconds": secs, "heads": heads,
        "attention_layers": req.attention_layers, "hidden_layers": req.hidden_layers,
        "edit": { "elements_touched": diff.entries.len(), "per_tensor": diff_stats(&diff) },
        "items": results,
    });
    std::fs::write(out.join("probe.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    println!("probe call {call}/{PROBE_BUDGET}: {} prompts in {secs:.1} s → {}", items.len(), out.join("probe.json").display());
}

fn cmd_inspect(a: &Args) {
    let mut lm = load();
    if a.has("--list") {
        for t in tensor_names(&lm.model) { println!("{}\t[{}, {}]", t.name, t.rows, t.cols); }
        if lm.model.config.tie_embeddings { println!("(lm_head.weight is tied to model.embed_tokens.weight)"); }
        return;
    }
    let (edits, _) = edits_arg(a);
    apply(&mut lm.model, &edits).unwrap_or_else(|e| die(&e));
    let name = a.req("--tensor");
    let out = a.req("--out");
    let (data, rows, cols) = tensor_ref(&lm.model, &name).unwrap_or_else(|e| die(&e));
    let (rr, cr) = (range(a.get("--rows"), rows, "--rows"), range(a.get("--cols"), cols, "--cols"));
    let sl: Vec<f32> = rr.clone().flat_map(|r| data[r * cols + cr.start..r * cols + cr.end].iter().copied()).collect();
    let shape = if rows == 1 { vec![cr.len()] } else { vec![rr.len(), cr.len()] };
    write_npy(Path::new(&out), &shape, &sl).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    println!("{name}[{}:{}, {}:{}] {:?} → {out}", rr.start, rr.end, cr.start, cr.end, shape);
}

fn table(label: &str, m: &Metrics) {
    let pct = |v: [f64; 6]| v.iter().map(|x| format!("{:>9.1}", x * 100.0)).collect::<String>();
    println!("{label:24}{} | NLL {:.4}", pct(m.pooled(true)), m.nll);
    println!("{:24}{}", "   oldest first", pct(m.cal[0]));
    println!("{:24}{}", "   newest first", pct(m.cal[1]));
    println!("{:24}{}", "   raw pooled", pct(m.pooled(false)));
}

fn cmd_final(a: &Args) {
    let (edits, edits_fnv) = edits_arg(a);
    let n_worlds = a.num("--worlds", 8) as usize;
    let seed = a.num("--seed", 0);
    let n_controls = a.num("--controls", 3) as usize;
    let worlds: Vec<Timeline> = (0..n_worlds).map(heldout_timeline).collect();
    let mut lm = load();
    let base_fp = fingerprint(&lm.model);
    let time = |what: &str, lm: &FrozenLm| { let t = Instant::now(); eprintln!("[{what}]"); let m = evaluate(lm, &worlds, true); eprintln!("[{what}] {:.0} s", t.elapsed().as_secs_f64()); m };
    let base = time("base", &lm);
    let diff = apply(&mut lm.model, &edits).unwrap_or_else(|e| die(&e));
    let stats = diff_stats(&diff);
    let edited = time("edited", &lm);
    revert(&mut lm.model, &diff).unwrap_or_else(|e| die(&format!("REVERT FAILED: {e}")));
    let controls_edits = random_controls(&lm.model, &stats, n_controls, seed).unwrap_or_else(|e| die(&e));
    let mut controls = Vec::new();
    let mut control_stats = Vec::new();
    for (i, c) in controls_edits.iter().enumerate() {
        let d = apply(&mut lm.model, c).unwrap_or_else(|e| die(&e));
        control_stats.push(diff_stats(&d));
        controls.push(time(&format!("control {i}"), &lm));
        revert(&mut lm.model, &d).unwrap_or_else(|e| die(&format!("REVERT FAILED: {e}")));
    }
    assert_eq!(fingerprint(&lm.model), base_fp, "weights back at base");

    println!("WSP-1 final: {MODEL}, held-out E8 worlds 0..{n_worlds} ({} items per kind), edits {edits_fnv}", base.items.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("/"));
    println!("calibrated accuracy (%), pooled over both note orders unless marked");
    println!("{:24}{}", "", KINDS.iter().map(|k| format!("{:>9}", format!("{k:?}"))).collect::<String>());
    table("BASE", &base);
    table("EDITED", &edited);
    for (i, c) in controls.iter().enumerate() { table(&format!("CONTROL {i}"), c); }
    println!("edit: {} elements touched; net per tensor:", diff.entries.len());
    for (t, s) in &stats { println!("  {t}: {} changed, ‖Δ‖ = {:.6e}", s.changed, s.norm); }
    for (i, cs) in control_stats.iter().enumerate() {
        let (n, norm) = cs.values().fold((0usize, 0f64), |(n, x), s| (n + s.changed, x + s.norm * s.norm));
        println!("  control {i} (as applied): {n} changed, ‖Δ‖ = {:.6e}", norm.sqrt());
    }
    for (o, name) in ["oldest first", "newest first"].iter().enumerate() {
        println!("per order, {name}: Current {:+.1}, Previous {:+.1} points", (edited.cal[o][0] - base.cal[o][0]) * 100.0, (edited.cal[o][1] - base.cal[o][1]) * 100.0);
    }
    println!("edited == base on every metric and score: {}", edited == base);
    let (pass, lines) = verdict(&base, &edited, &controls);
    for l in &lines { println!("  {l}"); }
    println!("WSP-1 verdict (pooled calibrated): {}", if pass { "EDITED" } else { "NOT EDITED" });
    if let Some(p) = a.get("--out") {
        let doc = serde_json::json!({
            "model": MODEL, "worlds": n_worlds, "seed": seed, "edits_fnv": edits_fnv, "base_fingerprint": base_fp,
            "kinds": KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>(),
            "base": base, "edited": edited, "controls": controls, "edit_stats": stats, "control_stats": control_stats,
            "verdict": if pass { "EDITED" } else { "NOT EDITED" }, "checks": lines,
        });
        std::fs::write(&p, serde_json::to_string_pretty(&doc).unwrap()).unwrap_or_else(|e| die(&format!("{p}: {e}")));
        println!("report → {p}");
    }
}
