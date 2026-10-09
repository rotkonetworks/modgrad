//! Trace-intervention faithfulness eval (cf. arXiv 2609.22245).
//!
//! For each position the policy decides normally and exposes its trace. The
//! decision is then re-run (a) with the trace masked (all zeros) and (b) with
//! the trace swapped for another position's trace (position i+1 mod n). If the
//! move rarely changes under intervention, the trace is not what drives the
//! decision. Policies without trace support are reported as unsupported.

use crate::policy::Policy;
use serde::Serialize;
use shakmaty::{Chess, Position};

#[derive(Clone, Debug, Serialize)]
pub struct FaithfulnessReport {
    pub policy: String,
    pub positions: usize,
    pub supported: bool,
    /// Fraction of decisions whose move changed when the trace was zeroed.
    pub masked_change_rate: f64,
    /// Fraction of decisions whose move changed when given another position's trace.
    pub swapped_change_rate: f64,
    /// Fraction where re-running with the policy's OWN trace changed the move
    /// (should be 0; non-zero means the hook is not a faithful replay).
    pub self_replay_change_rate: f64,
}

pub fn trace_intervention_eval(policy: &mut dyn Policy, positions: &[Chess]) -> FaithfulnessReport {
    let ps: Vec<&Chess> = positions.iter().filter(|p| !p.is_game_over()).collect();
    let mut rep = FaithfulnessReport {
        policy: policy.name(),
        positions: ps.len(),
        supported: false,
        masked_change_rate: 0.0,
        swapped_change_rate: 0.0,
        self_replay_change_rate: 0.0,
    };
    let decided: Vec<_> = ps.iter().map(|p| policy.choose_traced(p)).collect();
    if ps.is_empty() || decided.iter().any(|(_, t)| t.is_none()) {
        return rep;
    }
    rep.supported = true;
    let n = ps.len();
    let (mut masked, mut swapped, mut selfc) = (0usize, 0usize, 0usize);
    for i in 0..n {
        let (m, t) = (&decided[i].0, decided[i].1.as_ref().unwrap());
        let zero = vec![0f32; t.len()];
        let other = decided[(i + 1) % n].1.as_ref().unwrap();
        let Some(mm) = policy.choose_with_trace(ps[i], &zero) else {
            rep.supported = false;
            return rep;
        };
        let ms = policy.choose_with_trace(ps[i], other).unwrap_or(*m);
        let mr = policy.choose_with_trace(ps[i], t).unwrap_or(*m);
        masked += (mm != *m) as usize;
        swapped += (ms != *m) as usize;
        selfc += (mr != *m) as usize;
    }
    rep.masked_change_rate = masked as f64 / n as f64;
    rep.swapped_change_rate = swapped as f64 / n as f64;
    rep.self_replay_change_rate = selfc as f64 / n as f64;
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{GreedyMaterial, TracedGreedy};
    use rand::{Rng, SeedableRng, rngs::StdRng};

    #[test]
    fn stub_trace_is_causal_and_untraced_is_unsupported() {
        let mut rng = StdRng::seed_from_u64(5);
        let mut positions = vec![];
        for _ in 0..40 {
            let mut p = Chess::default();
            for _ in 0..rng.random_range(4..40) {
                let ms = p.legal_moves();
                if ms.is_empty() {
                    break;
                }
                p.play_unchecked(ms[rng.random_range(0..ms.len())]);
            }
            positions.push(p);
        }
        let r = trace_intervention_eval(&mut TracedGreedy, &positions);
        assert!(r.supported);
        assert_eq!(r.self_replay_change_rate, 0.0);
        assert!(r.masked_change_rate > 0.3, "{r:?}");
        let r = trace_intervention_eval(&mut GreedyMaterial::new(0), &positions);
        assert!(!r.supported);
    }
}
