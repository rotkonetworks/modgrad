//! E27 (docs/design/e27-latest.md): does the episodic tier's read find the
//! *latest* change of a fact? Reader-free. E26's store (every event line,
//! `when` = flat index), queried with the question text; selection rules over
//! K5 and BM25 (K3) scores; scored against the simulator's `last_event`.
//!
//!   e27_latest --split train --seed 1 --episodes 20 --out DIR   # selection: prints the chosen rule
//!   e27_latest --split test  --seed 0 --episodes 60 --out DIR --rule NAME   # primary: NAME − SIM-TOP1
//!   … --keys k6k7   # E28 (docs/design/e28-token-key.md): late-interaction keys K6/K7, TOP1 and
//!                   # RECENCY-λ; K5's SIM-TOP1 and RECENCY-1 appended as references (not selectable)

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};
use modgrad_lm_memory_bench::state_track::{build_split, Domain, Split};

/// A selection rule over one key's scores. K5 rules keep E27's names.
#[derive(Clone, Copy)]
enum Rule { Top1(Key), KLatest(Key, usize), Recency(Key, f32) }

const LAMBDAS: [f32; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
const KS: [usize; 4] = [1, 5, 10, 20];

/// E27's rule set (all selectable).
fn e27_rules() -> Vec<Rule> {
    let mut r = vec![Rule::Top1(Key::K5)];
    r.extend([5, 10, 20].map(|k| Rule::KLatest(Key::K5, k)));
    r.extend([5, 10, 20].map(|k| Rule::KLatest(Key::K3, k)));
    r.extend(LAMBDAS.map(|l| Rule::Recency(Key::K5, l)));
    r
}
/// E28's selectable rules, in table order.
fn e28_rules() -> Vec<Rule> {
    Key::TOKEN.iter().flat_map(|&k| std::iter::once(Rule::Top1(k)).chain(LAMBDAS.map(|l| Rule::Recency(k, l)))).collect()
}

impl Rule {
    fn key(self) -> Key { match self { Rule::Top1(k) | Rule::KLatest(k, _) | Rule::Recency(k, _) => k } }
    fn name(self) -> String {
        let kn = |k: Key| match k { Key::K5 => "SIM".to_string(), Key::K3 => "BM25".to_string(), k => k.name().to_string() };
        match self {
            Rule::Top1(k) => format!("{}-TOP1", kn(k)),
            Rule::KLatest(k, n) => format!("{}-{n}-LATEST", kn(k)),
            Rule::Recency(Key::K5, l) => format!("RECENCY-{l}"),
            Rule::Recency(k, l) => format!("{}-RECENCY-{l}", kn(k)),
        }
    }
}

/// Indices sorted by descending score (ties to the earlier index).
fn ranked(s: &[f32]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..s.len()).collect();
    o.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    o
}

fn select(rule: Rule, sim: &[f32]) -> usize {
    match rule {
        Rule::Top1(_) => ranked(sim)[0],
        Rule::KLatest(_, k) => { let o = ranked(sim); *o[..k.min(o.len())].iter().max().unwrap() }
        Rule::Recency(_, l) => {
            let n = sim.len() as f32;
            let m = sim.iter().sum::<f32>() / n;
            let sd = (sim.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
            let s: Vec<f32> = sim.iter().enumerate().map(|(i, x)| (x - m) / sd + l * i as f32 / (n - 1.0).max(1.0)).collect();
            ranked(&s)[0]
        }
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let split = match val("--split").as_deref() { Some("train") => Split::Train, Some("test") => Split::Test, s => panic!("--split train|test, got {s:?}") };
    let seed: u64 = val("--seed").expect("--seed").parse().unwrap();
    let n: usize = val("--episodes").map_or(20, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    let rule = val("--rule");
    let e28 = val("--keys").as_deref() == Some("k6k7");
    // Selectable rules first; references after (E28 only).
    let (rules, selectable): (Vec<Rule>, usize) = if e28 {
        let mut r = e28_rules();
        let n = r.len();
        r.extend([Rule::Top1(Key::K5), Rule::Recency(Key::K5, 1.0)]);
        (r, n)
    } else { let r = e27_rules(); let n = r.len(); (r, n) };
    let base = rules.iter().position(|r| r.name() == "SIM-TOP1").unwrap();
    // Recall@k is reported for these two keys.
    let (ka, kb) = if e28 { (Key::K6, Key::K7) } else { (Key::K5, Key::K3) };
    let mut keys: Vec<Key> = rules.iter().map(|r| r.key()).chain([ka, kb]).collect();
    keys.sort_by_key(|k| *k as usize);
    keys.dedup();
    std::fs::create_dir_all(&out).unwrap();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };

    let units = build_split(&[Domain::People, Domain::Inventory], n, &[40, 60, 80], seed, split);
    // Per question: (unit, domain, bin, exact per rule, value hit per rule, K5 recall@k, BM25 recall@k).
    struct Row { unit: usize, domain: &'static str, bin: &'static str, exact: Vec<bool>, value: Vec<bool>, sim_at: Vec<bool>, bm_at: Vec<bool> }
    let mut rows: Vec<Row> = Vec::new();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    for (ui, u) in units.iter().enumerate() {
        if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
        let mut ix = KeyIndex::new(&lm, CALIBRATION);
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        for l in &lines { ix.add(l); }
        for q in &u.ep.questions {
            let Some(last) = q.last_event else { continue };
            let sc: Vec<(Key, Vec<f32>)> = keys.iter().map(|&k| (k, ix.scores(k, &q.text))).collect();
            let of = |k: Key| &sc.iter().find(|(x, _)| *x == k).unwrap().1;
            let sel: Vec<usize> = rules.iter().map(|&r| select(r, of(r.key()))).collect();
            let (rs, rb) = (ranked(of(ka)), ranked(of(kb)));
            let row = Row {
                unit: ui, domain: u.domain.label(), bin: q.age.bin(),
                exact: sel.iter().map(|&s| s == last).collect(),
                value: sel.iter().map(|s| q.value_events.contains(s)).collect(),
                sim_at: KS.iter().map(|&k| rs[..k.min(rs.len())].contains(&last)).collect(),
                bm_at: KS.iter().map(|&k| rb[..k.min(rb.len())].contains(&last)).collect(),
            };
            serde_json::to_writer(&mut f, &serde_json::json!({"unit": ui, "domain": row.domain, "kind": q.kind, "bin": row.bin, "last": last, "rules": rules.iter().map(|r| r.name()).collect::<Vec<_>>(),
                "selected": sel, "question": q.text, "last_text": lines[last], "selected_text": sel.iter().map(|&i| lines[i].as_str()).collect::<Vec<_>>(), "exact": row.exact, "value": row.value, "recall_keys": [ka.name(), kb.name()], "a_at": row.sim_at, "b_at": row.bm_at})).unwrap();
            use std::io::Write;
            writeln!(f).unwrap();
            rows.push(row);
        }
        eprintln!("unit {ui}/{} ({} {} events) done", units.len(), u.domain.label(), u.n_events);
    }

    let pct = |c: usize, n: usize| if n == 0 { f64::NAN } else { 100.0 * c as f64 / n as f64 };
    let mut lines = vec![format!("E27 | {split:?} seed {seed} | {} units | {} questions with a single answering event | cells: exact / value hit{}", units.len(), rows.len(), if e28 { " | E28 keys; last two rules are K5 references" } else { "" })];
    let groups: Vec<(String, Box<dyn Fn(&Row) -> bool>)> = {
        let mut g: Vec<(String, Box<dyn Fn(&Row) -> bool>)> = Vec::new();
        for d in ["PEOPLE", "INVENTORY"] {
            g.push((d.to_string(), Box::new(move |r: &Row| r.domain == d)));
            for b in ["0", "1", "2", "3+"] { g.push((format!("  {d} age {b}"), Box::new(move |r: &Row| r.domain == d && r.bin == b))); }
        }
        g.push(("POOLED".into(), Box::new(|_: &Row| true)));
        g
    };
    for (label, keep) in &groups {
        let rs: Vec<&Row> = rows.iter().filter(|r| keep(r)).collect();
        lines.push(format!("{label} (n={}): {}", rs.len(), rules.iter().enumerate()
            .map(|(k, r)| format!("{} {:.1}/{:.1}", r.name(), pct(rs.iter().filter(|x| x.exact[k]).count(), rs.len()), pct(rs.iter().filter(|x| x.value[k]).count(), rs.len())))
            .collect::<Vec<_>>().join(" | ")));
        if !label.starts_with(' ') {
            let kl = |k: Key| if k == Key::K3 { "BM25" } else { k.name() };
            lines.push(format!("  recall@{{1,5,10,20}} of last_event: {} {} | {} {}", kl(ka),
                (0..KS.len()).map(|k| format!("{:.1}", pct(rs.iter().filter(|x| x.sim_at[k]).count(), rs.len()))).collect::<Vec<_>>().join("/"), kl(kb),
                (0..KS.len()).map(|k| format!("{:.1}", pct(rs.iter().filter(|x| x.bm_at[k]).count(), rs.len()))).collect::<Vec<_>>().join("/")));
        }
    }
    let pooled = |k: usize| pct(rows.iter().filter(|x| x.exact[k]).count(), rows.len());
    match split {
        Split::Train => {
            // Highest pooled exact; ties to the earlier (simpler) rule in table order.
            let best = (0..selectable).fold(0, |b, k| if pooled(k) > pooled(b) { k } else { b });
            lines.push(format!("SELECTED (train, pooled exact): {} {:.1}", rules[best].name(), pooled(best)));
        }
        Split::Test => {
            if let Some(rule) = rule {
                let k = rules[..selectable].iter().position(|r| r.name() == rule).unwrap_or_else(|| panic!("unknown rule {rule}"));
                let units_seen: std::collections::BTreeSet<usize> = rows.iter().map(|r| r.unit).collect();
                let d: Vec<f64> = units_seen.iter().map(|&u| {
                    let rs: Vec<&Row> = rows.iter().filter(|r| r.unit == u).collect();
                    100.0 * (rs.iter().filter(|r| r.exact[k]).count() as f64 - rs.iter().filter(|r| r.exact[base]).count() as f64) / rs.len() as f64
                }).collect();
                let m = d.iter().sum::<f64>() / d.len() as f64;
                let sd = (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (d.len().max(2) - 1) as f64).sqrt();
                let se = sd / (d.len() as f64).sqrt();
                let word = if m >= 20.0 && m > 2.0 * se { "YES" } else if m < 20.0 { "NO" } else { "INCONCLUSIVE" };
                lines.push(format!("PRIMARY {rule} − SIM-TOP1 (pooled exact; per-episode mean {m:+.1}, sd {sd:.1}, se {se:.1}, {} episodes; pooled {:.1} vs {:.1}) → {word}",
                    d.len(), pooled(k), pooled(base)));
            }
        }
    }
    let s = lines.join("\n") + "\n";
    print!("{s}");
    std::fs::write(out.join("summary.txt"), &s).unwrap();
}
