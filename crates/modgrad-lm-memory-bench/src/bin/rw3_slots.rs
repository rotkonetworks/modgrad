//! RW-3 (docs/design/rw3-slots.md): write-time state per (entity, attribute),
//! on E27/E28's units and measure. Reader-free.
//!
//! Given structure: one slot per (entity, attribute) a question can ask about;
//! an event's candidate slots are those of the entities its text names (word
//! match against the domain's entity list). Learned: the write policy, i.e.
//! for each candidate slot, whether this event overwrites it. A slot holds the
//! last event written to it; a question reads its (entity, attribute) slot.
//!
//!   MODGRAD_BACKEND=cpu rw3_slots --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!                                 [--e28-rows benchmarks/e28_token_key/test/rows.jsonl] [--variety 0]
//!
//! `--variety N` (RW-3c, docs/design/rw3c-write-variety.md): the training-only wording level of the
//! Train split (0 = RW-3; 1 = 4x the wordings per event type). Test is unchanged at any level.
//!
//! Policy input, per (event, named entity): the frozen SmolLM2-360M hidden
//! state after block 22 at the entity's tokens (mean) and at the event's last
//! token, plus the mention's relative position; z-scored with Train statistics.
//! Policy: MLP → one logit per attribute (PEOPLE place, PEOPLE manager, INVENTORY location).
//!
//! Arms:
//! - RULE-ALL: every candidate slot is written (a slot = the last event naming its entity).
//! - RULE-FIRST: only the first-named entity's slots.
//! - SUP: the policy trained on the simulator's change log (Train split).
//! - RL: the policy trained on the questions alone, no log. The reward of a slot is 1 if the
//!   event it finally holds set the asked key to its current value. With independent write
//!   decisions P(final = i) = p_i · Π_{j later} (1 − p_j), so the expected reward is exact;
//!   the loss is −log of it. Only the slots a Train question asks about give a signal.
//! - ORACLE: written from the log (harness check, must be 100%).

use std::io::Write;
use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::{asked, attr_id, extract, slots, train_policy, Mlp, UnitData, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, build_split_v, slot_entities, Domain, Split, Unit};


fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));
    let variety = num("--variety", 0);

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;

    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split_v(&doms, n_train, &[40, 60, 80], 1, Split::Train, variety);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    let t0 = std::time::Instant::now();
    eprintln!("train variety level {variety}");
    let feats = |units: &[Unit], label: &str| -> Vec<UnitData> {
        units.iter().enumerate().map(|(i, u)| {
            if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
            if i % 20 == 0 { eprintln!("{label} features: unit {i}/{} ({:.0}s)", units.len(), t0.elapsed().as_secs_f32()); }
            extract(&lm, u, dim)
        }).collect()
    };
    let mut train = feats(&train_u, "train");
    let mut test = feats(&test_u, "test");

    // z-score with Train statistics.
    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in &train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for d in train.iter_mut().chain(test.iter_mut()) { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }

    // How often the log's changing entity is among the candidates (mention coverage).
    let cover = |units: &[Unit], data: &[UnitData]| -> f64 {
        let (mut hit, mut tot) = (0usize, 0usize);
        for (u, d) in units.iter().zip(data) {
            let (names, suf) = slot_entities(u.domain);
            for (ev, key) in &u.ep.changes {
                let Some((ent, at)) = names.iter().enumerate().find_map(|(i, n)| suf.iter().position(|s| format!("{n}{s}") == *key).map(|a| (i, a))) else { continue };
                tot += 1;
                hit += usize::from(d.cands.iter().zip(&d.y).any(|(c, y)| c.event == *ev && c.entity == ent && y[at]));
            }
        }
        hit as f64 / tot.max(1) as f64
    };
    eprintln!("train: {} units, {} candidates | test: {} units, {} candidates | change coverage train {:.4} test {:.4}",
        train.len(), n, test.len(), test.iter().map(|d| d.cands.len()).sum::<usize>(), cover(&train_u, &train), cover(&test_u, &test));

    // Train the two learned arms, 3 seeds each.
    let lr = 1e-3f32;
    let mut models: Vec<(String, Mlp)> = Vec::new();
    for arm in ["SUP", "RL"] { for seed in 0..3u64 {
        let m = train_policy(arm, &format!("{arm}"), din, seed, epochs, lr, &train, &train_u);
        models.push((format!("{arm}-S{seed}"), m));
    } }

    // Evaluate on Test.
    let arms: Vec<String> = ["ORACLE", "RULE-ALL", "RULE-FIRST"].iter().map(|s| s.to_string()).chain(models.iter().map(|(n, _)| n.clone())).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    // decision quality vs the log, per learned model: (tp, fp, fn) overall and on held-out-template events
    let mut conf = vec![[[0usize; 3]; 2]; models.len()];
    let mut n_rows = 0;
    for (ui, (u, d)) in test_u.iter().zip(&test).enumerate() {
        let zs: Vec<Vec<f32>> = models.iter().map(|(_, m)| m.forward(&d.x).1).collect();
        for (mi, z) in zs.iter().enumerate() { for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr {
            let w = z[i * N_ATTR + attr_id(d.domain, a)] > 0.0;
            let k = if w && d.y[i][a] { 0 } else if w { 1 } else if d.y[i][a] { 2 } else { continue };
            conf[mi][0][k] += 1;
            if c.heldout_tpl { conf[mi][1][k] += 1; }
        } } }
        let mut tables = vec![slots(d, &|i, a| d.y[i][a]), slots(d, &|_, _| true), slots(d, &|i, _| d.cands[i].first)];
        for z in &zs { tables.push(slots(d, &|i, a| z[i * N_ATTR + attr_id(d.domain, a)] > 0.0)); }
        for q in &u.ep.questions {
            let Some(last) = q.last_event else { continue };
            let slot = asked(d.domain, &q.text, q.kind);
            let got: Vec<Option<usize>> = tables.iter().map(|t| slot.and_then(|s| t.get(&s).copied())).collect();
            writeln!(f, "{}", serde_json::json!({"unit": ui, "domain": d.domain.label(), "kind": q.kind, "bin": q.age.bin(), "question": q.text, "last": last,
                "variety": variety, "arms": arms, "exact": got.iter().map(|g| *g == Some(last)).collect::<Vec<_>>(),
                "value": got.iter().map(|g| g.map_or(false, |e| q.value_events.contains(&e))).collect::<Vec<_>>()})).unwrap();
            n_rows += 1;
        }
    }
    let prf = |c: [usize; 3]| { let (p, r) = (c[0] as f64 / (c[0] + c[1]).max(1) as f64, c[0] as f64 / (c[0] + c[2]).max(1) as f64); format!("P {:.3} R {:.3} F1 {:.3}", p, r, 2.0 * p * r / (p + r).max(1e-9)) };
    let mut s = format!("RW-3 | Test seed 0 | {} units | {n_rows} questions with a single answering event | train {} units, {epochs} epochs | train variety {variety}\n", test.len(), train.len());
    for (mi, (n, _)) in models.iter().enumerate() { s += &format!("write decisions vs log, {n}: all events {} | held-out-template events {}\n", prf(conf[mi][0]), prf(conf[mi][1])); }
    std::fs::write(out.join("decisions.txt"), &s).unwrap();
    print!("{s}");
}
