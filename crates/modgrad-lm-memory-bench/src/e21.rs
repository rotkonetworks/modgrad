//! E21 (docs/design/e21-good-views-night.md): good views in the night. E19's
//! night with one change: the teacher of each training cue reads one of five
//! wordings of the fact (W0 = E19's statement, W1–W4 hand-written), and the
//! prefix cue of each W1–W4 joins E19's cues. W5 is held out of every pool
//! and gives the CUE-W5 metric. The bin is `bin/e21_views.rs`; this module
//! holds the pure parts (table, content-word rule, cue plan, verdict).

use modgrad_compute::neuron::SimpleRng;
use serde::{Deserialize, Serialize};

use crate::bench::Fact;
use crate::fc1::{gain, mean_std};

/// Wordings per relation (bench.rs TEMPLATES order: cat, job, birthplace,
/// colour, car, allergy), W0..W5, spec §1 verbatim. W0 is E19's statement.
pub const WORDINGS: [[&str; 6]; 6] = [
    ["{P}'s cat is called {X}.", "{P} has a cat called {X}.", "The cat that lives with {P} goes by {X}.", "{X} is {P}'s cat.",
     "{P} calls the family cat {X}.", "{P}'s cat answers to {X}."],
    ["{P} works as a {X}.", "{P} is employed as a {X}.", "By trade, {P} is a {X}.", "{P}'s job: {X}.",
     "{P} has worked as a {X} for years.", "{P} trained to be a {X}."],
    ["{P} was born in {X}.", "{P} comes from {X}.", "{X} is where {P} was born.", "{P}'s birthplace is {X}.",
     "{P} was born and raised in {X}.", "{P} first saw the light of day in {X}."],
    ["{P}'s favourite colour is {X}.", "{P}'s top colour is {X}.", "Of all colours, {P} prefers {X}.", "{X} is {P}'s favourite colour.",
     "Ask {P} for a favourite colour and you will hear {X}.", "{P} always picks {X} over any other colour."],
    ["{P} drives a {X}.", "{P} is behind the wheel of a {X}.", "{P} drives around in a {X} these days.", "The {X} parked outside belongs to {P}.",
     "{P} gets around in a {X}.", "{P} bought a {X} last year."],
    ["{P} is allergic to {X}.", "{P} breaks out in hives after eating {X}.", "{P} can't eat {X}.", "{P} has an allergy to {X}.",
     "{P} reacts badly to {X}.", "{P} must stay away from {X}."],
];

/// W0..W4 train (teacher contexts and prefix cues); W5 never does.
pub const N_TRAIN: usize = 5;
pub const HELD_OUT: usize = 5;

pub fn render(w: &str, p: &str, x: &str) -> String { w.replace("{P}", p).replace("{X}", x) }

/// The person of a `fact_set_large` fact: every E19 statement starts with
/// the (one-word) name.
pub fn person(f: &Fact) -> String {
    f.statement.split(|c: char| !c.is_alphanumeric()).next().unwrap().to_string()
}

/// The prefix cue of a wording: its text before `{X}`, rendered and trimmed.
/// `None` if that text does not name the person (wordings that open with the
/// value, or "The {X} …"): such wordings teach but give no cue. For W0 this
/// equals `rehearse::prefix_cue` of the statement (the value is last).
pub fn wording_prefix(w: &str, p: &str) -> Option<String> {
    let head = &w[..w.find("{X}")?];
    head.contains("{P}").then(|| head.replace("{P}", p).trim_end().to_string())
}

/// The teacher context of wording `k` for `f` (relation `r`): "{wording}\n".
pub fn teacher_context(f: &Fact, r: usize, k: usize) -> String {
    assert!(k < N_TRAIN, "W{k} is held out: never a teacher");
    format!("{}\n", render(WORDINGS[r][k], &person(f), &f.answer))
}

// ------------------------------------------------------------ content-word rule

/// Function words of length ≥ 4 that are not content words. Spec §1's rule
/// says "content word (length ≥ 4)"; without this list birthplace W1 "comes
/// from" would clash with "originally from" on "from" (rehearse.rs's
/// `anchors` treats "from" and "with" as stop words too).
const FUNCTION_WORDS: &[&str] = &["what", "which", "does", "from", "with", "that", "this", "have", "will", "where", "when", "there", "over"];

/// Simple stem: strip "ing", "ed" or "s", then a trailing "e" (so name =
/// named, like = likes = liked, live = lives = living).
pub fn stem(w: &str) -> String {
    let w = w.to_lowercase();
    let mut s: &str = &w;
    for suf in ["ing", "ed", "s"] {
        if s.len() > suf.len() + 2 && s.ends_with(suf) { s = &s[..s.len() - suf.len()]; break; }
    }
    s.strip_suffix('e').filter(|t| t.len() >= 3).unwrap_or(s).to_string()
}

/// Stems of the content words (length ≥ 4, not function words) of `text`,
/// placeholders removed.
pub fn content_stems(text: &str) -> Vec<String> {
    text.replace("{P}", " ").replace("{X}", " ").split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase())
        .filter(|w| w.len() >= 4 && !FUNCTION_WORDS.contains(&w.as_str())).map(|w| stem(&w)).collect()
}

/// Content words of `wording` shared with `question` and not in `statement`.
pub fn violations(wording: &str, question: &str, statement: &str) -> Vec<String> {
    let (q, s) = (content_stems(question), content_stems(statement));
    content_stems(wording).into_iter().filter(|w| q.contains(w) && !s.contains(w)).collect()
}

// ------------------------------------------------------------ E22's question cues

/// E22 (docs/design/e22-question-cues.md): two hand-written question cues per
/// relation, rendered "Q: {question}\nA:" with `{P}` the person; the teacher
/// is E19's statement. Chosen by the teacher pre-check's pass rate
/// (`bin/e22_qc_check`), never by recall.
pub const QUESTION_CUES: [[&str; 2]; 6] = [
    ["What is {P}'s cat called?", "What do people call {P}'s cat?"],
    ["What is {P}'s job title?", "{P}'s profession?"],
    ["Where was {P} born?", "Where is {P}'s birthplace?"],
    ["Name {P}'s favourite colour.", "Tell me {P}'s favourite colour."],
    ["Which brand does {P} drive?", "Which brand of vehicle does {P} drive?"],
    ["What does {P} have an allergy to?", "Name what {P} is allergic to."],
];

/// A fact's E22 question cue texts.
pub fn question_cues(f: &Fact, relation: usize) -> Vec<String> {
    QUESTION_CUES[relation].iter().map(|q| format!("Q: {}\nA:", q.replace("{P}", &person(f)))).collect()
}

// ------------------------------------------------------------ the cue plan

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CueSource { E19Prefix, E19Question, Wording(usize) }

/// One candidate training cue, before the teacher check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate { pub text: String, pub source: CueSource }

impl Candidate {
    pub fn is_e19(&self) -> bool { matches!(self.source, CueSource::E19Prefix | CueSource::E19Question) }
}

/// A kept training cue and the wording its teacher reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CueSpec { pub text: String, pub teacher: usize, pub source: CueSource }

/// Rng of the teacher-wording draws: fixed, seed-independent (E19's cues are
/// seed-independent too), and separate from the per-seed rng that draws the
/// bank and fillers, so the initial bank is E19-R's.
pub const DRAW_SEED: u64 = 21_000;

/// Candidate cues per trained fact: E19's candidate texts (its prefix cue,
/// then its self-written questions, in E19's order), then the prefix cue of
/// each W1–W4 that names the person and isn't already a cue.
pub fn plan_cues(facts: &[Fact], relation: &[usize], e19_texts: &[Vec<String>]) -> Vec<Vec<Candidate>> {
    assert_eq!(facts.len(), relation.len());
    assert_eq!(facts.len(), e19_texts.len());
    facts.iter().zip(relation).zip(e19_texts).map(|((f, &r), e19)| {
        let p = person(f);
        assert_eq!(render(WORDINGS[r][0], &p, &f.answer), f.statement, "W0 must be E19's statement");
        let mut v: Vec<Candidate> = e19.iter().map(|t| Candidate { text: t.clone(),
            source: if t.starts_with("Q:") { CueSource::E19Question } else { CueSource::E19Prefix } }).collect();
        for k in 1..N_TRAIN {
            if let Some(t) = wording_prefix(WORDINGS[r][k], &p) {
                if !v.iter().any(|c| c.text == t) { v.push(Candidate { text: t, source: CueSource::Wording(k) }); }
            }
        }
        v
    }).collect()
}

/// Which wordings a candidate may draw (amendment 1 and its decision): an
/// E19-origin candidate only if it passes under W0 (E19's own check), so the
/// E19-origin kept set is exactly E19's cue set; then any passing W0–W4.
/// A W1–W4 prefix cue: any passing wording.
pub fn eligible(cands: &[Vec<Candidate>], passes: &[Vec<[bool; N_TRAIN]>]) -> Vec<Vec<[bool; N_TRAIN]>> {
    cands.iter().zip(passes).map(|(cs, ps)| { assert_eq!(cs.len(), ps.len()); cs.iter().zip(ps).map(|(c, p)| if c.is_e19() && !p[0] { [false; N_TRAIN] } else { *p }).collect() }).collect()
}

/// Amendment 1: each cue's teacher is drawn uniformly among the W0–W4 that
/// pass the anchor check for it (`passes[f][c][k]`), with `DRAW_SEED`, in
/// plan order; `None` (no rng call) if none passes, and the cue is dropped.
pub fn draw_teachers(passes: &[Vec<[bool; N_TRAIN]>]) -> Vec<Vec<Option<usize>>> {
    let mut rng = SimpleRng::new(DRAW_SEED);
    passes.iter().map(|pf| pf.iter().map(|p| {
        let ok: Vec<usize> = (0..N_TRAIN).filter(|&k| p[k]).collect();
        (!ok.is_empty()).then(|| ok[rng.below(ok.len())])
    }).collect()).collect()
}

/// The kept cues: candidates with a drawn teacher, in plan order.
pub fn keep_cues(cands: &[Vec<Candidate>], draws: &[Vec<Option<usize>>]) -> Vec<Vec<CueSpec>> {
    cands.iter().zip(draws).map(|(cs, ds)| {
        assert_eq!(cs.len(), ds.len());
        cs.iter().zip(ds).filter_map(|(c, d)| d.map(|t| CueSpec { text: c.text.clone(), teacher: t, source: c.source })).collect()
    }).collect()
}

/// Amendment 1's invariants. Panics unless: every kept cue's teacher passes
/// its check; the E19-origin kept cues are exactly the E19 candidates that
/// pass under W0 (E19's cue set); a W1–W4 prefix cue is kept iff some
/// wording passes; and a fact is left without cues only if E19 had none. Returns (E19's cue count, the
/// facts without cues).
pub fn check_kept(cands: &[Vec<Candidate>], passes: &[Vec<[bool; N_TRAIN]>], kept: &[Vec<CueSpec>]) -> (usize, Vec<usize>) {
    let (mut n_e19, mut empty) = (0, Vec::new());
    for (f, ((cs, ps), ks)) in cands.iter().zip(passes).zip(kept).enumerate() {
        let mut it = ks.iter();
        let mut e19_f = 0;
        for (c, p) in cs.iter().zip(ps) {
            let keep = if c.is_e19() { p[0] } else { p.iter().any(|&x| x) };
            if c.is_e19() && p[0] { n_e19 += 1; e19_f += 1; }
            if keep {
                let k = it.next().unwrap_or_else(|| panic!("fact {f}: passing cue {:?} not kept", c.text));
                assert_eq!(k.text, c.text, "fact {f}: kept cues out of plan order");
                assert!(p[k.teacher], "fact {f}: cue {:?} drew W{} which fails the check", c.text, k.teacher);
            }
        }
        assert!(it.next().is_none(), "fact {f}: a kept cue that is neither in E19's set nor a passing W prefix cue");
        if ks.is_empty() {
            assert_eq!(e19_f, 0, "fact {f}: no cue kept though E19 had {e19_f}");
            empty.push(f);
        }
    }
    (n_e19, empty)
}

/// Panics if any training cue or teacher context touches W5: no cue equals,
/// or starts with, W5's prefix, and no teacher is W5.
pub fn assert_w5_absent(facts: &[Fact], relation: &[usize], plan: &[Vec<CueSpec>]) {
    for ((f, &r), cs) in facts.iter().zip(relation).zip(plan) {
        let p = person(f);
        let w5 = render(WORDINGS[r][HELD_OUT], &p, &f.answer);
        let w5p = wording_prefix(WORDINGS[r][HELD_OUT], &p).expect("every W5 has a prefix cue");
        for c in cs {
            assert!(c.teacher < N_TRAIN, "W5 as a teacher: {c:?}");
            assert!(!c.text.starts_with(&w5p) && !c.text.contains(&w5), "W5 in a training cue: {c:?}");
            assert_ne!(teacher_context(f, r, c.teacher).trim_end(), w5);
        }
    }
}

// ------------------------------------------------------------ rows and verdict

/// One seed's rows, fractions over the facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeedRow {
    pub seed: u64,
    pub init_para: f32,
    pub init_cue: f32,
    pub para: f32,
    pub cue: f32,
    /// Control facts, TRAINED.
    pub ctrl_para: f32,
    pub ctrl_cue: f32,
    /// Calibration NLL with the trained bank minus memory-off.
    pub drift: f32,
    /// CUE-W5 (prefix of the held-out wording), INIT and TRAINED; `None` for E19-R (not measured).
    pub init_cue_w5: Option<f32>,
    pub cue_w5: Option<f32>,
}

/// E19-R's per-seed lines, from `benchmarks/e20_dream/e19r.err` (E20's gate
/// run: `E18_TRAIN_READ=1 E20_ARM=e19r NIGHT0_SEEDS=3 e18_dream`, GPU build),
/// as counts over 30 facts:
///   seed 0: INIT para 30.0 cue 33.3 | TRAINED para 63.3 cue 70.0 | control TRAINED para 40.0 cue 33.3 | NLL drift -0.0022
///   seed 1: INIT para 30.0 cue 33.3 | TRAINED para 50.0 cue 70.0 | control TRAINED para 26.7 cue 20.0 | NLL drift +0.0304
///   seed 2: INIT para 30.0 cue 33.3 | TRAINED para 56.7 cue 63.3 | control TRAINED para 30.0 cue 13.3 | NLL drift +0.0153
/// Control NONE: para 26.7 (8/30), cue 20.0 (6/30). Checked against the file by a test.
pub fn e19r_rows() -> Vec<SeedRow> {
    let c = |n: u32| n as f32 / 30.0;
    [(0, 19, 21, 12, 10, -0.0022), (1, 15, 21, 8, 6, 0.0304), (2, 17, 19, 9, 4, 0.0153)].iter()
        .map(|&(seed, para, cue, cp, cc, drift)| SeedRow { seed, init_para: c(9), init_cue: c(10), para: c(para), cue: c(cue),
            ctrl_para: c(cp), ctrl_cue: c(cc), drift, init_cue_w5: None, cue_w5: None }).collect()
}
pub const E19R_CTRL_NONE_PARA: f32 = 8.0 / 30.0;
pub const E19R_CTRL_NONE_CUE: f32 = 6.0 / 30.0;

/// Spec §3's verdict lines: GV-NIGHT against E19-R, paired by seed. Gains
/// are TRAINED − INIT per seed; Δ and pooled std as E19 (`fc1::gain` on the
/// two arms' per-seed gains). Control is each arm's TRAINED − NONE.
pub fn verdict(gv: &[SeedRow], e19r: &[SeedRow], ctrl_none_para: f32, ctrl_none_cue: f32) -> (Vec<String>, &'static str) {
    verdict_for("GV-NIGHT", gv, e19r, ctrl_none_para, ctrl_none_cue)
}

/// [`verdict`] for any arm against E19-R (E22 registers E21's rules).
pub fn verdict_for(arm: &str, gv: &[SeedRow], e19r: &[SeedRow], ctrl_none_para: f32, ctrl_none_cue: f32) -> (Vec<String>, &'static str) {
    let pairs: Vec<(&SeedRow, &SeedRow)> = gv.iter().filter_map(|a| e19r.iter().find(|b| b.seed == a.seed).map(|b| (a, b))).collect();
    let mut out = Vec::new();
    if pairs.is_empty() { out.push(format!("no seed of {arm} is paired with E19-R")); return (out, "NO PAIRED SEEDS"); }
    let pct = |x: f32| x * 100.0;
    let col = |f: &dyn Fn(&SeedRow) -> f32, first: bool| pairs.iter().map(|(a, b)| f(if first { a } else { b })).collect::<Vec<f32>>();
    let para_g = |r: &SeedRow| r.para - r.init_para;
    let cue_g = |r: &SeedRow| r.cue - r.init_cue;
    let (dp, sp) = gain(&col(&para_g, true), &col(&para_g, false));
    let (dc, sc) = gain(&col(&cue_g, true), &col(&cue_g, false));
    let gv_cp = mean_std(&col(&|r| r.ctrl_para, true)).0 - ctrl_none_para;
    let gv_cc = mean_std(&col(&|r| r.ctrl_cue, true)).0 - ctrl_none_cue;
    let e_cp = mean_std(&col(&|r| r.ctrl_para, false)).0 - E19R_CTRL_NONE_PARA;
    let e_cc = mean_std(&col(&|r| r.ctrl_cue, false)).0 - E19R_CTRL_NONE_CUE;
    let drift = mean_std(&col(&|r| r.drift, true)).0;
    let seeds: Vec<u64> = pairs.iter().map(|(a, _)| a.seed).collect();
    out.push(format!("paired seeds {seeds:?}"));
    out.push(format!("PARA gain: {arm} {:+.1}, E19-R {:+.1} → Δ {:+.1} (pooled std {:.1})",
        pct(mean_std(&col(&para_g, true)).0), pct(mean_std(&col(&para_g, false)).0), pct(dp), pct(sp)));
    out.push(format!("CUE gain:  {arm} {:+.1}, E19-R {:+.1} → Δ {:+.1} (pooled std {:.1})",
        pct(mean_std(&col(&cue_g, true)).0), pct(mean_std(&col(&cue_g, false)).0), pct(dc), pct(sc)));
    out.push(format!("control TRAINED − NONE (para / cue): {arm} {:+.1} / {:+.1}, E19-R {:+.1} / {:+.1}", pct(gv_cp), pct(gv_cc), pct(e_cp), pct(e_cc)));
    out.push(format!("calibration drift: {arm} {:+.4}, E19-R {:+.4}", drift, mean_std(&col(&|r| r.drift, false)).0));
    let w5: Vec<f32> = pairs.iter().filter_map(|(a, _)| Some(a.cue_w5? - a.init_cue_w5?)).collect();
    if !w5.is_empty() {
        let (m, s) = mean_std(&w5);
        out.push(format!("CUE-W5 gain ({arm}, TRAINED − INIT; reported, does not decide; E19-R did not measure it): {:+.1} (std {:.1})", pct(m), pct(s)));
    }
    let better = dp >= 0.05 && dp > 2.0 * sp && dc >= -0.05 && gv_cp.abs() <= 0.10 && gv_cc.abs() <= 0.10 && drift.abs() <= 0.05;
    let word = if better { "BETTER" } else if dp.abs() < 0.05 { "NO GAIN" } else if dp <= -0.05 { "WORSE" } else { "INCONCLUSIVE" };
    out.push(format!("→ {word}"));
    (out, word)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::{fact_set_large, relation_templates, LARGE_PER_RELATION};
    use modgrad_lm_memory::rehearse::prefix_cue;

    fn words(s: &str) -> Vec<String> { s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect() }

    #[test]
    fn w0_is_e19s_statement() {
        for (r, (st, _)) in relation_templates().iter().enumerate() { assert_eq!(WORDINGS[r][0], *st, "relation {r}"); }
    }

    #[test]
    fn every_wording_renders_person_and_value_once() {
        for row in &WORDINGS { for w in row {
            assert_eq!(w.matches("{P}").count(), 1, "{w}");
            assert_eq!(w.matches("{X}").count(), 1, "{w}");
        } }
        for (i, f) in fact_set_large(0).iter().enumerate() {
            let (r, p) = (i / LARGE_PER_RELATION, person(f));
            for w in &WORDINGS[r] {
                let ws = words(&render(w, &p, &f.answer));
                assert_eq!(ws.iter().filter(|x| **x == p.to_lowercase()).count(), 1, "{w} / {p}");
                assert_eq!(ws.iter().filter(|x| **x == f.answer.to_lowercase()).count(), 1, "{w} / {}", f.answer);
            }
        }
    }

    #[test]
    fn stemmer_unifies_forms() {
        assert_eq!(stem("name"), stem("named"));
        assert_eq!(stem("like"), stem("likes"));
        assert_eq!(stem("liked"), stem("likes"));
        assert_eq!(stem("living"), stem("lives"));
        assert_eq!(stem("owns"), stem("own"));
        assert_eq!(stem("colours"), stem("colour"));
        assert_ne!(stem("city"), stem("cat"));
        // The rule catches the first draft's breaks the spec lists.
        let q = relation_templates();
        assert!(!violations("{P}'s cat is named {X}.", q[0].1, q[0].0).is_empty(), "name / named");
        assert!(!violations("{P} likes {X} best.", q[3].1, q[3].0).is_empty(), "likes / like");
        assert!(!violations("{P} comes from the city of {X}.", q[2].1, q[2].0).is_empty(), "city");
        assert!(!violations("{X} makes {P} ill.", q[5].1, q[5].0).is_empty(), "makes");
        assert!(!violations("{P} earns a living as a {X}.", q[1].1, q[1].0).is_empty(), "living");
    }

    #[test]
    fn question_cues_do_not_leak() {
        let all = fact_set_large(0);
        for (r, (st, q)) in relation_templates().iter().enumerate() {
            for w in QUESTION_CUES[r] {
                let v = violations(w, q, st);
                assert!(v.is_empty(), "relation {r} {w:?} shares {v:?} with {q:?}");
                assert_ne!(w.to_lowercase(), q.to_lowercase());
                for short in ["car", "own", "ill"] { assert!(!w.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|x| x == short), "{w:?} has {short:?}"); }
            }
        }
        for (i, f) in all.iter().enumerate() {
            for c in question_cues(f, i / LARGE_PER_RELATION) {
                assert!(!c.to_lowercase().contains(&f.question.to_lowercase()));
                assert!(!c.contains(f.statement.rsplit(' ').next().unwrap().trim_end_matches('.')), "{c:?} names the value of {:?}", f.statement);
                assert!(c.contains(&person(f)));
            }
        }
    }

    #[test]
    fn no_wording_shares_a_content_word_with_its_question() {
        for (r, (st, q)) in relation_templates().iter().enumerate() {
            for (k, w) in WORDINGS[r].iter().enumerate() {
                let v = violations(w, q, st);
                assert!(v.is_empty(), "relation {r} W{k} {w:?} shares {v:?} with {q:?}");
            }
        }
    }

    fn e19() -> (Vec<Fact>, Vec<usize>, Vec<Vec<String>>) {
        let all = fact_set_large(0);
        let ix: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).collect();
        let facts: Vec<Fact> = ix.iter().map(|&i| all[i].clone()).collect();
        let rel: Vec<usize> = ix.iter().map(|&i| i / LARGE_PER_RELATION).collect();
        // E19's candidates: the prefix cue plus a stand-in self-written question.
        let texts = facts.iter().map(|f| vec![prefix_cue(&f.statement).unwrap(), format!("Q: Tell me about {}?\nA:", person(f))]).collect();
        (facts, rel, texts)
    }

    #[test]
    fn w0_prefix_is_e19s_prefix_cue_and_w5_always_has_one() {
        for (i, f) in fact_set_large(0).iter().enumerate() {
            let (r, p) = (i / LARGE_PER_RELATION, person(f));
            assert_eq!(wording_prefix(WORDINGS[r][0], &p), prefix_cue(&f.statement), "{}", f.statement);
            assert!(wording_prefix(WORDINGS[r][HELD_OUT], &p).is_some_and(|c| c.contains(&p)));
        }
    }

    /// A pass matrix for the plan: `f(fact, cue, wording)`.
    fn passes_by(plan: &[Vec<Candidate>], mut f: impl FnMut(usize, usize, usize) -> bool) -> Vec<Vec<[bool; N_TRAIN]>> {
        plan.iter().enumerate().map(|(i, cs)| (0..cs.len()).map(|c| std::array::from_fn(|k| f(i, c, k))).collect()).collect()
    }

    #[test]
    fn w5_is_absent_from_every_training_pool() {
        let (facts, rel, texts) = e19();
        let plan = plan_cues(&facts, &rel, &texts);
        let kept = keep_cues(&plan, &draw_teachers(&passes_by(&plan, |_, _, _| true)));
        assert_w5_absent(&facts, &rel, &kept);
        for ((f, &r), cs) in facts.iter().zip(&rel).zip(&kept) {
            let w5p = wording_prefix(WORDINGS[r][HELD_OUT], &person(f)).unwrap();
            assert!(cs.iter().all(|c| c.text != w5p && c.teacher != HELD_OUT && c.source != CueSource::Wording(HELD_OUT)));
        }
        // E19's cues first, in order; then the W1–W4 prefix cues that name the person.
        for (cs, t) in plan.iter().zip(&texts) { assert_eq!(cs.iter().take(t.len()).map(|c| c.text.clone()).collect::<Vec<_>>(), *t); }
        let n_w: usize = plan.iter().flatten().filter(|c| matches!(c.source, CueSource::Wording(_))).count();
        assert_eq!(n_w, 30 * 4 - 5 * 4, "cat W3, birthplace W2, colour W3, car W3 have no prefix naming the person");
    }

    #[test]
    fn drawn_teachers_pass_and_e19s_cues_are_kept() {
        let (facts, rel, texts) = e19();
        let plan = plan_cues(&facts, &rel, &texts);
        // A pseudo-random pass matrix; facts 0 and 1 have nothing passing, fact 2
        // only W cues passing (no E19 cue under W0), fact 3 only W0 on E19 cues.
        let mut rng = SimpleRng::new(7);
        let mut ps = passes_by(&plan, |_, _, _| rng.below(3) == 0);
        for (i, pf) in ps.iter_mut().enumerate() {
            for (c, p) in pf.iter_mut().enumerate() {
                let e19 = plan[i][c].is_e19();
                match i { 0 | 1 => *p = [false; N_TRAIN], 2 => *p = [!e19; N_TRAIN], 3 => *p = std::array::from_fn(|k| e19 && k == 0), _ => {} }
            }
        }
        // Some E19 candidates fail W0 but pass another wording: they must be dropped.
        let mut n_alt = 0;
        for i in 4..ps.len() { for (c, p) in ps[i].iter_mut().enumerate() {
            if plan[i][c].is_e19() && c % 2 == 1 { p[0] = false; p[3] = true; n_alt += 1; }
        } }
        assert!(n_alt > 0);
        let draws = draw_teachers(&eligible(&plan, &ps));
        assert_eq!(draws, draw_teachers(&eligible(&plan, &ps)), "reproducible");
        let kept = keep_cues(&plan, &draws);
        let (n_e19, empty) = check_kept(&plan, &ps, &kept);
        // Every kept cue's teacher passes; every E19 cue (W0 passes) is present.
        for (f, ks) in kept.iter().enumerate() {
            for k in ks { let c = plan[f].iter().position(|c| c.text == k.text).unwrap(); assert!(ps[f][c][k.teacher]); }
            for (c, p) in plan[f].iter().zip(&ps[f]) { if c.is_e19() && p[0] { assert!(ks.iter().any(|k| k.text == c.text), "E19 cue {:?} dropped", c.text); } }
            // The E19-origin kept set is exactly E19's set (W0 passes), nothing more.
            let kept_e19: Vec<&str> = ks.iter().filter(|k| !matches!(k.source, CueSource::Wording(_))).map(|k| k.text.as_str()).collect();
            let e19_set: Vec<&str> = plan[f].iter().zip(&ps[f]).filter(|(c, p)| c.is_e19() && p[0]).map(|(c, _)| c.text.as_str()).collect();
            assert_eq!(kept_e19, e19_set, "fact {f}");
        }
        let want: usize = plan.iter().zip(&ps).map(|(cs, pf)| cs.iter().zip(pf).filter(|(c, p)| c.is_e19() && p[0]).count()).sum();
        assert_eq!(n_e19, want);
        assert_eq!(empty, vec![0, 1]);
        assert!(kept[3].iter().all(|k| k.teacher == 0 && k.source != CueSource::Wording(1)));
        assert!(!kept[2].is_empty() && kept[2].iter().all(|k| matches!(k.source, CueSource::Wording(_))));
        // A fact with no cue although E19 had one is caught.
        let mut bad = kept.clone();
        bad[3].clear();
        assert!(std::panic::catch_unwind(|| check_kept(&plan, &ps, &bad)).is_err());
        // Drawing on the raw passes keeps E19 cues that fail W0: caught.
        let loose = keep_cues(&plan, &draw_teachers(&ps));
        assert!(std::panic::catch_unwind(|| check_kept(&plan, &ps, &loose)).is_err());
        // A drawn teacher that fails is caught.
        let mut bad = kept.clone();
        bad[3][0].teacher = 1;
        assert!(std::panic::catch_unwind(|| check_kept(&plan, &ps, &bad)).is_err());
    }

    #[test]
    fn draw_is_uniform_over_passing_wordings() {
        // 6000 cues, W1 always fails, the rest pass: each of W0, W2, W3, W4 ≈ 1/4.
        let ps = vec![vec![[true, false, true, true, true]; 6000]];
        let d = draw_teachers(&ps);
        let mut n = [0usize; N_TRAIN];
        for t in &d[0] { n[t.unwrap()] += 1; }
        assert_eq!(n[1], 0);
        for k in [0, 2, 3, 4] { assert!((n[k] as f64 / 6000.0 - 0.25).abs() < 0.03, "{n:?}"); }
    }

    #[test]
    fn e19r_rows_match_the_e20_log() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/e20_dream/e19r.err");
        let Ok(log) = std::fs::read_to_string(&path) else { eprintln!("{}: absent, skipped", path.display()); return };
        let rows = e19r_rows();
        let mut n = 0;
        for l in log.lines().filter(|l| l.starts_with("seed ") && l.contains("INIT para")) {
            let num = |key: &str, nth: usize| -> f32 { l.match_indices(key).nth(nth).map(|(i, _)| l[i + key.len()..].split_whitespace().next().unwrap().parse().unwrap()).unwrap() };
            let seed: u64 = l[5..].split(':').next().unwrap().parse().unwrap();
            let r = rows.iter().find(|r| r.seed == seed).unwrap();
            let close = |a: f32, b: f32| (a * 100.0 - b).abs() < 0.06;
            assert!(close(r.init_para, num("para ", 0)) && close(r.init_cue, num("cue ", 0)));
            assert!(close(r.para, num("para ", 1)) && close(r.cue, num("cue ", 1)));
            assert!(close(r.ctrl_para, num("para ", 2)) && close(r.ctrl_cue, num("cue ", 2)));
            assert!((r.drift - num("drift ", 0)).abs() < 1e-4);
            n += 1;
        }
        assert_eq!(n, 3, "three seed lines in e19r.err");
        assert!(log.contains("control NONE para 26.7 cue 20.0"));
    }

    #[test]
    fn verdict_rules() {
        let e = e19r_rows();
        let shift = |dp: f32, dc: f32| e.iter().map(|r| SeedRow { para: r.para + dp, cue: r.cue + dc, init_cue_w5: Some(0.3), cue_w5: Some(0.4), ..r.clone() }).collect::<Vec<_>>();
        let v = |rows: &[SeedRow]| verdict(rows, &e, E19R_CTRL_NONE_PARA, E19R_CTRL_NONE_CUE).1;
        // Δ +10 with E19-R's own spread (pooled std 6.7 points: 2× is 13.3) → INCONCLUSIVE.
        assert_eq!(v(&shift(0.10, 0.0)), "INCONCLUSIVE");
        assert_eq!(v(&shift(0.20, 0.0)), "BETTER");
        assert_eq!(v(&shift(0.20, -0.10)), "INCONCLUSIVE", "cue lower by more than 5");
        assert_eq!(v(&shift(0.0, 0.0)), "NO GAIN");
        assert_eq!(v(&shift(0.03, 0.0)), "NO GAIN");
        assert_eq!(v(&shift(-0.10, 0.0)), "WORSE");
        // E19-R's control para is +5.6 over NONE: +5 more is outside ±10.
        let mut c = shift(0.20, 0.0);
        for r in c.iter_mut() { r.ctrl_para += 0.05; }
        assert_eq!(v(&c), "INCONCLUSIVE");
        let mut d = shift(0.20, 0.0);
        for r in d.iter_mut() { r.drift = 0.06; }
        assert_eq!(v(&d), "INCONCLUSIVE");
    }
}
