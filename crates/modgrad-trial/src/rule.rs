//! The decision rule: paired statistics, verdicts, status, frontier.

use crate::record::{Protocol, Status, Verdict};
use std::collections::HashSet;

/// Paired difference summary: `gain` is the mean per-seed improvement,
/// `se` its standard error (sample standard deviation, n - 1, over sqrt n).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Paired {
    pub gain: f64,
    pub se: f64,
    pub n: usize,
}

/// Pair `scores` with `parent_scores` by position. Differences are
/// `score - parent` (negated when lower is better). `None` if the lengths
/// differ, fewer than two pairs exist, or any value is not finite.
pub fn paired(scores: &[f64], parent_scores: &[f64], higher_better: bool) -> Option<Paired> {
    let n = scores.len();
    if n != parent_scores.len() || n < 2 {
        return None;
    }
    if scores.iter().chain(parent_scores).any(|v| !v.is_finite()) {
        return None;
    }
    let sign = if higher_better { 1.0 } else { -1.0 };
    let d: Vec<f64> = scores.iter().zip(parent_scores).map(|(s, p)| sign * (s - p)).collect();
    let nf = n as f64;
    let gain = d.iter().sum::<f64>() / nf;
    let var = d.iter().map(|x| (x - gain) * (x - gain)).sum::<f64>() / (nf - 1.0);
    let se = var.sqrt() / nf.sqrt();
    if !gain.is_finite() || !se.is_finite() {
        return None;
    }
    Some(Paired { gain, se, n })
}

/// The booleans a verifier establishes before looking at scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flags {
    pub surface_ok: bool,
    pub sealed_ok: bool,
    pub budget_ok: bool,
    pub dev_digest_match: bool,
    /// Weight attempts: the reconstructed content hash matched. `None` for
    /// code attempts; `Some(false)` is `invalid`.
    pub content_ok: Option<bool>,
}

/// Verdict table: `invalid` if surface, sealed or budget failed; else
/// `not_reproduced` if the dev digest differs; else `holds` iff
/// `gain >= min_effect` and `gain > se_multiple * se`; else `fails`.
/// Missing statistics with every flag ok is `fails`.
pub fn verdict(protocol: &Protocol, flags: Flags, paired: Option<&Paired>) -> Verdict {
    if !(flags.surface_ok && flags.sealed_ok && flags.budget_ok) || flags.content_ok == Some(false) {
        return Verdict::Invalid;
    }
    if !flags.dev_digest_match {
        return Verdict::NotReproduced;
    }
    match paired {
        Some(p) if p.gain >= protocol.min_effect && p.gain > protocol.se_multiple * p.se => {
            Verdict::Holds
        }
        _ => Verdict::Fails,
    }
}

/// Status of an attempt from `(verdict, by_listed_verifier)` pairs. Only
/// listed verifiers count. `holds` alone is accepted; any of
/// fails/invalid/not_reproduced alone is rejected; both kinds together is
/// disputed; no listed check is open.
pub fn status(checks: &[(Verdict, bool)]) -> Status {
    let mut holds = false;
    let mut against = false;
    for (v, listed) in checks {
        if !listed {
            continue;
        }
        match v {
            Verdict::Holds => holds = true,
            _ => against = true,
        }
    }
    match (holds, against) {
        (true, true) => Status::Disputed,
        (true, false) => Status::Accepted,
        (false, true) => Status::Rejected,
        (false, false) => Status::Open,
    }
}

/// The chain of accepted attempts starting from the baseline. Input rows
/// are `(attempt_run_id, parent, accepted_at)` where `accepted_at` is the
/// creation time of the earliest `holds` check by a listed verifier, or
/// `None` if the attempt is not accepted. At each step the earliest
/// accepted child of the head wins (ties by smaller run id). Visited ids
/// are tracked, so malformed (cyclic or duplicated) input terminates.
pub fn frontier(attempts: &[(&str, &str, Option<u64>)]) -> Vec<String> {
    let mut chain = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut head = "baseline";
    seen.insert(head);
    loop {
        let next = attempts
            .iter()
            .filter(|(id, parent, at)| *parent == head && at.is_some() && !seen.contains(id))
            .min_by(|a, b| (a.2, a.0).cmp(&(b.2, b.0)));
        match next {
            Some((id, _, _)) => {
                seen.insert(id);
                chain.push((*id).to_string());
                head = id;
            }
            None => return chain,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARENT: [f64; 5] = [83.4, 83.8, 83.3, 84.5, 83.7];

    fn proto() -> Protocol {
        Protocol { dev_seeds: vec![1], hidden_seeds: 5, min_effect: 1.0, se_multiple: 2.0 }
    }
    const OK: Flags =
        Flags {
        surface_ok: true,
        sealed_ok: true,
        budget_ok: true,
        dev_digest_match: true,
        content_ok: None,
    };

    fn run(scores: [f64; 5], hb: bool) -> (Paired, Verdict) {
        let p = paired(&scores, &PARENT, hb).unwrap();
        let v = verdict(&proto(), OK, Some(&p));
        (p, v)
    }
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }

    // NOTE: the design appendix lists s.e. 0.0663325 for vector 1 and
    // 1.1129241 for vector 3; the sample-sd (n-1) values are below.
    #[test]
    fn vector_1_holds() {
        let (p, v) = run([85.2, 85.9, 85.1, 86.3, 85.6], true);
        close(p.gain, 1.88);
        close(p.se, 0.0583095);
        assert_eq!(p.n, 5);
        assert_eq!(v, Verdict::Holds);
    }

    #[test]
    fn vector_2_below_min_effect() {
        let (p, v) = run([84.0, 84.1, 83.2, 84.9, 83.5], true);
        close(p.gain, 0.20);
        close(p.se, 0.1516575);
        assert_eq!(v, Verdict::Fails);
    }

    #[test]
    fn vector_3_within_noise() {
        let (p, v) = run([86.0, 82.0, 87.5, 83.0, 86.0], true);
        close(p.gain, 1.16);
        close(p.se, 1.1927280);
        assert_eq!(v, Verdict::Fails);
    }

    #[test]
    fn vector_4_zero_variance_holds() {
        let (p, v) = run([84.5, 84.9, 84.4, 85.6, 84.8], true);
        close(p.gain, 1.10);
        assert!(p.se.abs() < 1e-12); // exactly 0 in exact arithmetic
        assert_eq!(v, Verdict::Holds);
    }

    #[test]
    fn lower_is_better_negates() {
        let (p, v) = run([85.2, 85.9, 85.1, 86.3, 85.6], false);
        close(p.gain, -1.88);
        close(p.se, 0.0583095);
        assert_eq!(v, Verdict::Fails);
        // and a real decrease holds
        let (p, v) = run([81.5, 81.9, 81.4, 82.6, 81.8], false);
        close(p.gain, 1.9);
        assert_eq!(v, Verdict::Holds);
    }

    #[test]
    fn paired_rejects_bad_input() {
        assert!(paired(&[1.0], &[1.0], true).is_none());
        assert!(paired(&[1.0, 2.0], &[1.0], true).is_none());
        assert!(paired(&[1.0, f64::NAN], &[1.0, 2.0], true).is_none());
        assert!(paired(&[1.0, 2.0], &[1.0, f64::INFINITY], true).is_none());
        assert!(paired(&[], &[], true).is_none());
    }

    #[test]
    fn verdict_precedence() {
        let p = Paired { gain: 5.0, se: 0.1, n: 5 };
        let mut f = OK;
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::Holds);
        f.dev_digest_match = false;
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::NotReproduced);
        f.surface_ok = false;
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::Invalid);
        let mut f = OK;
        f.sealed_ok = false;
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::Invalid);
        let mut f = OK;
        f.content_ok = Some(true);
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::Holds);
        f.content_ok = Some(false);
        assert_eq!(verdict(&proto(), f, Some(&p)), Verdict::Invalid);
        let mut f = OK;
        f.budget_ok = false;
        assert_eq!(verdict(&proto(), f, None), Verdict::Invalid);
        assert_eq!(verdict(&proto(), OK, None), Verdict::Fails);
    }

    #[test]
    fn verdict_boundaries() {
        // gain == min_effect passes the first test; gain == k*se fails the second.
        let p = Paired { gain: 1.0, se: 0.25, n: 5 };
        assert_eq!(verdict(&proto(), OK, Some(&p)), Verdict::Holds);
        let p = Paired { gain: 1.0, se: 0.5, n: 5 };
        assert_eq!(verdict(&proto(), OK, Some(&p)), Verdict::Fails);
    }

    #[test]
    fn status_table() {
        use Verdict::*;
        assert_eq!(status(&[]), Status::Open);
        assert_eq!(status(&[(Holds, false)]), Status::Open);
        assert_eq!(status(&[(Holds, true)]), Status::Accepted);
        assert_eq!(status(&[(Holds, true), (Fails, false)]), Status::Accepted);
        assert_eq!(status(&[(Fails, true)]), Status::Rejected);
        assert_eq!(status(&[(Invalid, true), (NotReproduced, true)]), Status::Rejected);
        assert_eq!(status(&[(Holds, true), (Fails, true)]), Status::Disputed);
        assert_eq!(status(&[(Holds, true), (NotReproduced, true)]), Status::Disputed);
    }

    #[test]
    fn frontier_chain_and_earliest_wins() {
        let a = [
            ("p/attempt.x.1", "baseline", Some(10)),
            ("p/attempt.x.2", "baseline", Some(5)),
            ("q/attempt.x.1", "p/attempt.x.2", Some(20)),
            ("q/attempt.x.2", "p/attempt.x.1", Some(30)),
            ("r/attempt.x.1", "q/attempt.x.1", None),
        ];
        assert_eq!(frontier(&a), vec!["p/attempt.x.2", "q/attempt.x.1"]);
    }

    #[test]
    fn frontier_ties_by_run_id() {
        let a = [("b", "baseline", Some(1)), ("a", "baseline", Some(1))];
        assert_eq!(frontier(&a), vec!["a"]);
    }

    #[test]
    fn frontier_off_chain_and_empty() {
        assert!(frontier(&[]).is_empty());
        let a = [("a", "zzz", Some(1)), ("b", "baseline", None)];
        assert!(frontier(&a).is_empty());
    }

    #[test]
    fn frontier_terminates_on_cycles() {
        // a -> b -> a (a also claims baseline via a duplicate row)
        let a = [
            ("a", "baseline", Some(1)),
            ("b", "a", Some(2)),
            ("a", "b", Some(3)),
        ];
        assert_eq!(frontier(&a), vec!["a", "b"]);
        // self-parent never entered
        assert!(frontier(&[("a", "a", Some(1))]).is_empty());
        // attempt named "baseline"
        assert!(frontier(&[("baseline", "baseline", Some(1))]).is_empty());
    }
}
