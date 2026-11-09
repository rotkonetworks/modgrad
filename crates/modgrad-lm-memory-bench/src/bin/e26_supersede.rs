//! E26 (docs/design/e26-supersession.md): the episodic tier on facts that
//! change. State-tracking's PEOPLE and INVENTORY episodes; every event line
//! stored once in order; the question recalls by E25's K5 key. Conditions
//! NONE / LAST-CHUNK / FULL / ORACLE-STATE (state_track's contexts) and
//! EP-TOP1 / EP-RECENT / EP-TOP5 (recalled events after the opening).
//!
//!   e26_supersede [--episodes 60] [--out DIR]

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::carried::{self, argmax, Condition};
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};
use modgrad_lm_memory_bench::state_track::{base_context, build, context, question_prompt, Domain, Question};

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
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };

    let units = build(&[Domain::People, Domain::Inventory], n, &[40, 60, 80], 0);
    // rows: (domain, age>=1, kind, per-condition (raw correct, calibrated correct, stale pick), gold@5)
    let mut rows: Vec<(Domain, bool, &'static str, Vec<(bool, bool, bool)>, bool)> = Vec::new();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for (ui, u) in units.iter().enumerate() {
        if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
        let mut ix = KeyIndex::new(&lm, CALIBRATION);
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        for l in &lines { ix.add(l); }
        let base = base_context(&u.ep);
        for q in &u.ep.questions {
            let s = ix.scores(Key::K5, &q.text);
            let mut order: Vec<usize> = (0..s.len()).collect();
            order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
            let top5: Vec<usize> = { let mut t = order[..5.min(order.len())].to_vec(); t.sort_unstable(); t };
            let ep_ctx = |ix: &[usize]| format!("{base}Events:\n{}\n", ix.iter().map(|&i| lines[i].as_str()).collect::<Vec<_>>().join("\n"));
            let ctxs: Vec<String> = vec![
                context(&u.ep, Condition::None, None), context(&u.ep, Condition::LastChunk, None), context(&u.ep, Condition::Full, None),
                context(&u.ep, Condition::Oracle, None), ep_ctx(&order[..1]), ep_ctx(&[*top5.last().unwrap()]), ep_ctx(&top5),
            ];
            let item = vec![(question_prompt(q), q.candidates.clone())];
            let sc: Vec<Vec<f32>> = ctxs.iter().map(|c| carried::score_context(&lm, c, &item).remove(0).sum).collect();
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

    let pct = |c: usize, n: usize| if n == 0 { f64::NAN } else { 100.0 * c as f64 / n as f64 };
    let mut lines = vec![format!("E26 | {name} | {n} episodes per domain (PEOPLE, INVENTORY) | key K5 | age >= 1 unless noted")];
    for d in [Some(Domain::People), Some(Domain::Inventory), None] {
        let rs: Vec<_> = rows.iter().filter(|r| r.1 && d.is_none_or(|d| r.0 == d)).collect();
        let lab = d.map_or("POOLED", |d| d.label());
        let cells = |k: usize, raw: bool| pct(rs.iter().filter(|r| if raw { r.3[k].0 } else { r.3[k].1 }).count(), rs.len());
        lines.push(format!("{lab} (n={}): {}", rs.len(), CONDS.iter().enumerate().map(|(k, c)| format!("{c} {:.1}/{:.1}", cells(k, false), cells(k, true))).collect::<Vec<_>>().join(" | ")));
        lines.push(format!("  (calibrated/raw); validity ORACLE-STATE − NONE raw {:+.1} (needs ≥ 20); gold-in-top5 {:.1}%; stale share of wrong (cal): {}",
            cells(3, true) - cells(0, true), pct(rs.iter().filter(|r| r.4).count(), rs.len()),
            CONDS.iter().enumerate().skip(1).map(|(k, c)| { let wrong = rs.iter().filter(|r| !r.3[k].1).count(); format!("{c} {:.0}%", pct(rs.iter().filter(|r| !r.3[k].1 && r.3[k].2).count(), wrong)) }).collect::<Vec<_>>().join(", ")));
    }
    // Primary: EP-TOP5 − LAST-CHUNK, pooled age >= 1, calibrated; std over episodes of per-episode differences.
    let rs: Vec<_> = rows.iter().filter(|r| r.1).collect();
    let d = pct(rs.iter().filter(|r| r.3[6].1).count(), rs.len()) - pct(rs.iter().filter(|r| r.3[1].1).count(), rs.len());
    lines.push(format!("PRIMARY EP-TOP5 − LAST-CHUNK (pooled, age >= 1, calibrated): {d:+.1} (episode-level std in rows.jsonl analysis)"));
    let s = lines.join("\n") + "\n";
    print!("{s}");
    std::fs::write(out.join("summary.txt"), &s).unwrap();
    let _ = Question::clone;
}
