//! E26 (docs/design/e26-supersession.md): the episodic tier on facts that
//! change. State-tracking's PEOPLE and INVENTORY episodes; every event line
//! stored once in order; the question recalls by E25's K5 key. Conditions
//! NONE / LAST-CHUNK / FULL / ORACLE-STATE (state_track's contexts) and
//! EP-TOP1 / EP-RECENT / EP-TOP5 (recalled events after the opening).
//!
//!   e26_supersede [--episodes 60] [--out DIR] [--shard i/k]   # shard: units with index % k == i, rows_i.jsonl
//!   e26_supersede --summarize [--out DIR]                       # the summary from every rows*.jsonl in DIR
//!   e26_supersede --oracle-slot [--out DIR]   # e28-token-key.md check: NONE / ORACLE-SLOT (the
//!                                             # last_event sentence alone) / ORACLE-STATE, age >= 1

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::carried::{self, argmax, Condition};
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};
use modgrad_lm_memory_bench::state_track::{base_context, build, context, question_prompt, Domain};

const CONDS: [&str; 7] = ["NONE", "LAST-CHUNK", "FULL", "ORACLE-STATE", "EP-TOP1", "EP-RECENT", "EP-TOP5"];

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let n: usize = val("--episodes").map_or(60, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").unwrap_or_else(|| "benchmarks/e26_supersede".into()));
    std::fs::create_dir_all(&out).unwrap();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };

    let (shard, nshard) = val("--shard").map_or((0, 1), |s| { let (a, b) = s.split_once('/').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) });
    if v.iter().any(|a| a == "--summarize") { summarize(&out, n); return; }
    let units = build(&[Domain::People, Domain::Inventory], n, &[40, 60, 80], 0);
    if v.iter().any(|a| a == "--oracle-slot") { oracle_slot(&lm, &units, &out); return; }
    // rows: (domain, age>=1, kind, per-condition (raw correct, calibrated correct, stale pick), gold@5)
    let mut rows: Vec<(Domain, bool, &'static str, Vec<(bool, bool, bool)>, bool)> = Vec::new();
    let mut f = std::fs::File::create(out.join(if nshard == 1 { "rows.jsonl".to_string() } else { format!("rows_{shard}.jsonl") })).unwrap();
    for (ui, u) in units.iter().enumerate() {
        if ui % nshard != shard { continue; }
        if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
        let mut ix = KeyIndex::new(&lm, CALIBRATION);
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        for l in &lines { ix.add(l); }
        let base = base_context(&u.ep);
        // The four fixed contexts are shared by every question of the episode: score them once.
        let items: Vec<(String, Vec<String>)> = u.ep.questions.iter().map(|q| (question_prompt(q), q.candidates.clone())).collect();
        let fixed: Vec<Vec<carried::Scored>> = [Condition::None, Condition::LastChunk, Condition::Full, Condition::Oracle].iter()
            .map(|&c| carried::score_context(&lm, &context(&u.ep, c, None), &items)).collect();
        for (qi, q) in u.ep.questions.iter().enumerate() {
            let s = ix.scores(Key::K5, &q.text);
            let mut order: Vec<usize> = (0..s.len()).collect();
            order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
            let top5: Vec<usize> = { let mut t = order[..5.min(order.len())].to_vec(); t.sort_unstable(); t };
            let ep_ctx = |ix: &[usize]| format!("{base}Events:\n{}\n", ix.iter().map(|&i| lines[i].as_str()).collect::<Vec<_>>().join("\n"));
            let ep_ctxs = [ep_ctx(&order[..1]), ep_ctx(&[*top5.last().unwrap()]), ep_ctx(&top5)];
            let item = vec![items[qi].clone()];
            let sc: Vec<Vec<f32>> = fixed.iter().map(|f| f[qi].sum.clone())
                .chain(ep_ctxs.iter().map(|c| carried::score_context(&lm, c, &item).remove(0).sum)).collect();
            let per: Vec<(bool, bool, bool)> = sc.iter().map(|x| {
                let cal = carried::calibrate(x, &sc[0]);
                let (pr, pc) = (argmax(x), argmax(&cal));
                (pr == q.gold, pc == q.gold, q.stale.contains(&pc))
            }).collect();
            let gold5 = top5.iter().any(|&i| lines[i].contains(q.candidates[q.gold].as_str()));
            let aged = matches!(q.age.bin(), "1" | "2" | "3+");
            serde_json::to_writer(&mut f, &serde_json::json!({"unit": ui, "domain": u.domain.label(), "kind": q.kind, "bin": q.age.bin(), "changes": q.changes,
                "raw": per.iter().map(|p| p.0).collect::<Vec<_>>(), "cal": per.iter().map(|p| p.1).collect::<Vec<_>>(), "gold5": gold5})).unwrap();
            use std::io::Write;
            writeln!(f).unwrap();
            rows.push((u.domain, aged, q.kind, per, gold5));
        }
        eprintln!("unit {ui}/{} ({} {} events) done", units.len(), u.domain.label(), u.n_events);
    }

    if nshard == 1 { summarize(&out, n); }
}

/// Spec §2's tables from every `rows*.jsonl` in `out`.
fn summarize(out: &std::path::Path, n: usize) {
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for e in std::fs::read_dir(out).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with("rows") && name.ends_with(".jsonl") {
            rows.extend(std::fs::read_to_string(e.path()).unwrap().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()));
        }
    }
    let aged = |r: &serde_json::Value| matches!(r["bin"].as_str().unwrap(), "1" | "2" | "3+");
    let b = |r: &serde_json::Value, f: &str, k: usize| r[f][k].as_bool().unwrap();
    let pct = |c: usize, n: usize| if n == 0 { f64::NAN } else { 100.0 * c as f64 / n as f64 };
    let units: std::collections::BTreeSet<u64> = rows.iter().map(|r| r["unit"].as_u64().unwrap()).collect();
    let mut lines = vec![format!("E26 | SmolLM2-360M | {n} episodes per domain registered, {} units scored | key K5 | age >= 1 | cells: calibrated/raw", units.len())];
    for d in ["PEOPLE", "INVENTORY", "POOLED"] {
        let rs: Vec<&serde_json::Value> = rows.iter().filter(|r| aged(r) && (d == "POOLED" || r["domain"] == d)).collect();
        let cell = |k: usize, f: &str| pct(rs.iter().filter(|r| b(r, f, k)).count(), rs.len());
        lines.push(format!("{d} (n={}): {}", rs.len(), CONDS.iter().enumerate().map(|(k, c)| format!("{c} {:.1}/{:.1}", cell(k, "cal"), cell(k, "raw"))).collect::<Vec<_>>().join(" | ")));
        lines.push(format!("  validity ORACLE-STATE − NONE (raw) {:+.1} (needs >= 20) | gold value in the 5 recalled events {:.1}%", cell(3, "raw") - cell(0, "raw"),
            pct(rs.iter().filter(|r| r["gold5"].as_bool().unwrap()).count(), rs.len())));
    }
    // Primary: EP-TOP5 − LAST-CHUNK, pooled, age >= 1, calibrated; paired per unit, std over units.
    let per_unit: Vec<f64> = units.iter().filter_map(|u| {
        let rs: Vec<&serde_json::Value> = rows.iter().filter(|r| aged(r) && r["unit"].as_u64() == Some(*u)).collect();
        (!rs.is_empty()).then(|| (rs.iter().filter(|r| b(r, "cal", 6)).count() as f64 - rs.iter().filter(|r| b(r, "cal", 1)).count() as f64) / rs.len() as f64 * 100.0)
    }).collect();
    let m = per_unit.iter().sum::<f64>() / per_unit.len().max(1) as f64;
    let sd = (per_unit.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (per_unit.len().max(2) - 1) as f64).sqrt();
    let se = sd / (per_unit.len() as f64).sqrt();
    let word = if m >= 10.0 && m > 2.0 * se { "YES" } else if m < 10.0 { "NO" } else { "INCONCLUSIVE" };
    lines.push(format!("PRIMARY EP-TOP5 − LAST-CHUNK (pooled, age >= 1, calibrated): {m:+.1} (per-episode sd {sd:.1}, se {se:.1}, {} episodes) → {word}", per_unit.len()));
    let s = lines.join("\n") + "\n";
    print!("{s}");
    std::fs::write(out.join("summary.txt"), &s).unwrap();
}


/// ORACLE-SLOT check: can the reader answer from the single event that last
/// changed the asked key? Questions with a `last_event`, age >= 1.
fn oracle_slot(lm: &FrozenLm, units: &[modgrad_lm_memory_bench::state_track::Unit], out: &std::path::Path) {
    let names = ["NONE", "ORACLE-SLOT", "ORACLE-STATE"];
    // (domain, raw correct, calibrated correct) per context.
    let mut rows: Vec<(&'static str, Vec<(bool, bool)>)> = Vec::new();
    for (ui, u) in units.iter().enumerate() {
        if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        let qs: Vec<&modgrad_lm_memory_bench::state_track::Question> = u.ep.questions.iter()
            .filter(|q| q.last_event.is_some() && matches!(q.age.bin(), "1" | "2" | "3+")).collect();
        if qs.is_empty() { continue; }
        let items: Vec<(String, Vec<String>)> = qs.iter().map(|q| (question_prompt(q), q.candidates.clone())).collect();
        let none = carried::score_context(lm, &context(&u.ep, Condition::None, None), &items);
        let state = carried::score_context(lm, &context(&u.ep, Condition::Oracle, None), &items);
        for (qi, q) in qs.iter().enumerate() {
            let ctx = format!("{}Events:\n{}\n", base_context(&u.ep), lines[q.last_event.unwrap()]);
            let slot = carried::score_context(lm, &ctx, &[items[qi].clone()]).remove(0);
            let per: Vec<(bool, bool)> = [&none[qi].sum, &slot.sum, &state[qi].sum].iter().map(|x| {
                let cal = carried::calibrate(x, &none[qi].sum);
                (argmax(x) == q.gold, argmax(&cal) == q.gold)
            }).collect();
            rows.push((u.domain.label(), per));
        }
        eprintln!("unit {ui}/{} done", units.len());
    }
    let pct = |c: usize, n: usize| 100.0 * c as f64 / n.max(1) as f64;
    let mut lines = vec![format!("ORACLE-SLOT check | SmolLM2-360M | {} units | age >= 1, questions with a last_event | cells: raw / calibrated", units.len())];
    for d in ["PEOPLE", "INVENTORY", "POOLED"] {
        let rs: Vec<&(&str, Vec<(bool, bool)>)> = rows.iter().filter(|r| d == "POOLED" || r.0 == d).collect();
        let cell = |k: usize| (pct(rs.iter().filter(|r| r.1[k].0).count(), rs.len()), pct(rs.iter().filter(|r| r.1[k].1).count(), rs.len()));
        let c: Vec<(f64, f64)> = (0..3).map(cell).collect();
        lines.push(format!("{d} (n={}): {} | ORACLE-SLOT − NONE (raw) {:+.1} → {}", rs.len(),
            names.iter().zip(&c).map(|(n, (r, k))| format!("{n} {r:.1}/{k:.1}")).collect::<Vec<_>>().join(" | "),
            c[1].0 - c[0].0, if c[1].0 - c[0].0 >= 20.0 { "VALID" } else { "INVALID" }));
    }
    let s = lines.join("\n") + "\n";
    print!("{s}");
    std::fs::create_dir_all(out).unwrap();
    std::fs::write(out.join("oracle_slot.txt"), &s).unwrap();
}
