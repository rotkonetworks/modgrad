//! Training a memory read over moments (ctm-lm.md §13): E9's recipe as a
//! library, so other experiments train and reuse the same read.
//!
//! A [`World`] is a timeline whose conversations were each run once to take
//! their turns' moments. The read learns, from training worlds only, to make
//! a fresh context behave like the model did in the lived conversations.

use modgrad_compute::neuron::SimpleRng;

use modgrad_lm_memory::adapter::{AdapterAdam, AdapterGrads, MemoryAdapter};
use crate::bench::TRAIN_FILLER;
use modgrad_lm_memory::distill::{student_grads, student_input, teacher, DistillConfig};
use modgrad_lm_memory::lm::FrozenLm;
use modgrad_lm_memory::moments::{capture_session, rows_for, Moment};
use crate::timeline::{Timeline, DAYS, PLACES};

pub struct World {
    pub t: Timeline,
    /// One per turn.
    pub moments: Vec<Moment>,
    /// Per conversation: its header and turn indices.
    pub sessions: Vec<(String, Vec<usize>)>,
}

pub fn header(day: usize, place: usize) -> String { format!("On {}, {}.", DAYS[day], PLACES[place]) }

/// Run each conversation of `t` once and keep its turns' moments at `layer`.
pub fn world(lm: &FrozenLm, layer: usize, t: Timeline) -> World {
    let n_s = t.turns.iter().map(|x| x.session).max().unwrap() + 1;
    let mut moments: Vec<Option<Moment>> = vec![None; t.turns.len()];
    let mut sessions = Vec::new();
    for s in 0..n_s {
        let idx: Vec<usize> = (0..t.turns.len()).filter(|&i| t.turns[i].session == s).collect();
        let h = header(t.turns[idx[0]].day, t.turns[idx[0]].place);
        let texts: Vec<String> = idx.iter().map(|&i| t.turns[i].text.clone()).collect();
        for (i, m) in idx.iter().zip(capture_session(lm, layer, &h, &texts)) { moments[*i] = Some(m); }
        sessions.push((h, idx));
    }
    World { t, moments: moments.into_iter().map(Option::unwrap).collect(), sessions }
}

/// The conversations holding `turns`, as lived (header and all turns), in
/// time order.
pub fn lived(w: &World, turns: &[usize]) -> String {
    let mut ss: Vec<usize> = turns.iter().map(|&i| w.t.turns[i].session).collect();
    ss.sort_unstable();
    ss.dedup();
    ss.iter().map(|&s| { let (h, idx) = &w.sessions[s]; format!("{h}\n{}\n", idx.iter().map(|&i| w.t.turns[i].text.clone()).collect::<Vec<_>>().join("\n")) })
        .collect::<String>()
}

/// Moment rows of `turns`, in the read's normalised space. Every moment
/// must come from the reader's model and layer.
pub fn bank(ad: &MemoryAdapter, w: &World, turns: &[usize]) -> Vec<f32> {
    let enc = &w.moments[0].enc;
    assert_eq!(enc.layer as usize, ad.layer, "moments taken at another layer than the read");
    let rows = rows_for(enc, turns.iter().map(|&i| &w.moments[i])).expect("stale moment");
    rows.chunks(ad.d).flat_map(|r| ad.normalise(r)).collect()
}

pub fn cue(q: &str, gold: &str) -> String { format!("Q: {q}\nA: {gold}") }

#[derive(Debug, Clone, Copy)]
pub struct TrainConfig { pub steps: usize, pub batch: usize, pub lr: f32, pub seed: u64 }

/// E9's recipe. Half of each batch: a question, the read over the moments
/// of its resolved turns (half the time with 1–6 other turns mixed in), the
/// lived conversations as teacher. The other half: filler with a random set
/// of moments, the plain model as teacher (silence off-cue). All read
/// parameters train. `log` gets (step, latent, kl) every 50 steps.
pub fn train_read(lm: &FrozenLm, ad0: &MemoryAdapter, train: &[World], cfg: &DistillConfig, tc: TrainConfig,
                  log: &mut dyn FnMut(usize, f32, f32)) -> MemoryAdapter {
    let mut rng = SimpleRng::new(9000 + tc.seed);
    let mut ad = ad0.clone();
    let mut opt = AdapterAdam::new(&ad, tc.lr);
    for step in 0..tc.steps {
        let mut g = None::<AdapterGrads>;
        let (mut lat, mut kl) = (0.0, 0.0);
        for b in 0..tc.batch {
            let w = &train[rng.below(train.len())];
            let n = w.t.turns.len();
            let (inp, tg, turns) = if b % 2 == 0 {
                let q = &w.t.questions[rng.below(w.t.questions.len())];
                let mut turns = q.resolved.clone();
                if rng.below(2) == 0 {
                    for _ in 0..1 + rng.below(6) { let j = rng.below(n); if !turns.contains(&j) { turns.push(j); } }
                }
                let c = lm.encode(&cue(&q.text, &q.candidates[0]));
                (student_input(&lm.model, ad.layer, &[], &c), teacher(&lm.model, &lm.encode(&lived(w, &q.resolved)), &c, &cfg.latent), turns)
            } else {
                let c = lm.encode(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())]);
                let turns: Vec<usize> = (0..1 + rng.below(6)).map(|_| rng.below(n)).collect();
                (student_input(&lm.model, ad.layer, &[], &c), teacher(&lm.model, &[], &c, &cfg.latent), turns)
            };
            let (p, gr, _) = student_grads(&lm.model, &ad, &bank(&ad, w, &turns), &inp, &tg, cfg);
            lat += p.latent;
            kl += p.kl;
            match &mut g { Some(acc) => acc.add(&gr), None => g = Some(gr) }
        }
        let mut g = g.unwrap();
        g.scale(1.0 / tc.batch as f32);
        opt.step(&mut ad, &g);
        if step % 50 == 0 || step + 1 == tc.steps { log(step, lat / tc.batch as f32, kl / tc.batch as f32); }
    }
    ad
}

/// Save a trained read (bincode), with the model it was trained on.
pub fn save(path: &std::path::Path, model: &str, ad: &MemoryAdapter) -> Result<(), String> {
    let bytes = bincode::serialize(&(model, ad)).map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

/// Load a read saved by [`save`]; refused if it was trained on another model.
pub fn load(path: &std::path::Path, model: &str) -> Result<MemoryAdapter, String> {
    let (m, ad): (String, MemoryAdapter) = bincode::deserialize(&std::fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if m != model { return Err(format!("read trained on {m}, not {model}")); }
    Ok(ad)
}
