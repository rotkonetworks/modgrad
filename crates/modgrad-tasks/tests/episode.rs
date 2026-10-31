//! Episode core: a toy walk on a line that asks all four question types,
//! and the `OneShot` adapter over every existing task.

use modgrad_tasks::episode::*;
use modgrad_tasks::{mix64, Split, Task};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;

// ---- toy domain ----

const DIR: Space = Space { name: "dir", n: 3 };
const MARK: Space = Space { name: "mark", n: 4 };
const HORIZON: u32 = 4;

struct Walk;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WalkCase {
    start: i32,
    seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WalkState {
    pos: i32,
    t: u32,
    marks: u32,
    points: u32,
}

impl Domain for Walk {
    type Case = WalkCase;
    type State = WalkState;
    type View = (i32, u32);

    fn name(&self) -> &'static str { "walk" }
    fn version(&self) -> &'static str { "1" }
    fn spaces(&self) -> Vec<Space> { vec![DIR, MARK] }
    fn sample(&self, rng: &mut dyn RngCore, _split: Split) -> WalkCase {
        WalkCase { start: (rng.next_u32() % 7) as i32 - 3, seed: rng.next_u64() }
    }
    fn key(&self, c: &WalkCase) -> u64 { mix64(c.seed ^ c.start as u64) }
    fn initial(&self, c: &WalkCase) -> WalkState {
        WalkState { pos: c.start, t: 0, marks: 0, points: 0 }
    }
    fn questions(&self, _c: &WalkCase, s: &WalkState) -> Questions {
        if s.t >= HORIZON {
            return vec![];
        }
        let opt = |k: &str, class| Opt { key: k.into(), text: format!("go {k}"), class };
        let mut dirs = vec![opt("stay", 1)];
        if s.pos > -3 { dirs.insert(0, opt("left", 0)); }
        if s.pos < 3 { dirs.push(opt("right", 2)); }
        let marks = ["a", "b", "c", "d"]
            .iter()
            .enumerate()
            .map(|(i, k)| Opt { key: (*k).into(), text: format!("mark {k}"), class: i as u32 })
            .collect();
        vec![
            ("dir".into(), Question::Choice { prompt: "where to?".into(), space: DIR, options: dirs }),
            ("boost".into(), Question::Bool { prompt: "double step?".into() }),
            ("marks".into(), Question::Subset { prompt: "which marks?".into(), space: MARK, options: marks }),
            ("bonus".into(), Question::Score { prompt: "how many points?".into(), levels: 3 }),
        ]
    }
    fn transition(&self, c: &WalkCase, s: &WalkState, a: &Answers) -> Result<WalkState, EpisodeError> {
        let qs = self.questions(c, s);
        let Question::Choice { options, .. } = &qs[0].1 else { unreachable!() };
        let (Answer::Choice { pick, .. }, Answer::Bool { p }, Answer::Subset { probs }, Answer::Score { level, .. }) =
            (&a[0].1, &a[1].1, &a[2].1, &a[3].1)
        else {
            return Err(EpisodeError::Domain("shape".into()));
        };
        let step = options[*pick].class as i32 - 1;
        let step = step * if *p > 0.5 { 2 } else { 1 };
        // Randomness from the case seed mixed with the step, not a live RNG.
        let drift = (mix64(c.seed ^ s.t as u64) % 2) as i32;
        Ok(WalkState {
            pos: s.pos + step + drift,
            t: s.t + 1,
            marks: s.marks + probs.iter().filter(|&&q| q > 0.5).count() as u32,
            points: s.points + level,
        })
    }
    fn view(&self, _c: &WalkCase, s: &WalkState) -> (i32, u32) { (s.pos, s.t) }
    fn outcome(&self, _c: &WalkCase, s: &WalkState, e: Ending) -> Outcome {
        let score = if e == Ending::Done { ((s.points + s.marks) as f32 / 24.0).min(1.0) } else { 0.0 };
        Outcome { score, facts: json!({ "pos": s.pos }) }
    }
}

/// Answers every question with its first (or last) option.
struct Rule { last: bool }

impl Decider<(i32, u32)> for Rule {
    fn name(&self) -> String { format!("rule-{}", if self.last { "last" } else { "first" }) }
    fn decide(&mut self, _v: &(i32, u32), qs: &Questions) -> Result<Answers, EpisodeError> {
        let one_hot = |n: usize, i: usize| (0..n).map(|j| (j == i) as u32 as f32).collect::<Vec<f32>>();
        Ok(qs.iter().map(|(id, q)| {
            let a = match q {
                Question::Bool { .. } => Answer::Bool { p: if self.last { 0.9 } else { 0.1 } },
                Question::Choice { options, .. } => {
                    let pick = if self.last { options.len() - 1 } else { 0 };
                    Answer::Choice { pick, probs: one_hot(options.len(), pick) }
                }
                Question::Subset { options, .. } => Answer::Subset {
                    probs: (0..options.len()).map(|i| if (i % 2 == 0) == self.last { 0.75 } else { 0.25 }).collect(),
                },
                Question::Score { levels, .. } => {
                    let level = if self.last { levels - 1 } else { 0 };
                    Answer::Score { level, probs: one_hot(*levels as usize, level as usize) }
                }
            };
            (id.clone(), a)
        }).collect())
    }
}

/// Answers like `Rule`, then corrupts the answers with `f`.
struct Corrupt(Box<dyn Fn(&mut Answers)>);

impl Decider<(i32, u32)> for Corrupt {
    fn name(&self) -> String { "corrupt".into() }
    fn decide(&mut self, v: &(i32, u32), qs: &Questions) -> Result<Answers, EpisodeError> {
        let mut a = Rule { last: false }.decide(v, qs)?;
        (self.0)(&mut a);
        Ok(a)
    }
}

fn case() -> WalkCase { WalkCase { start: 0, seed: 7 } }

fn play(decider: &mut dyn Decider<(i32, u32)>, limits: Limits) -> (RunResult<WalkState>, Trace) {
    let mut trace = Trace::new();
    let r = run(&Walk, &case(), decider, limits, &mut trace);
    (r, trace)
}

/// Entries with `repeated` cleared, to compare a replay with its source.
fn unrepeated(t: &Trace) -> Vec<Entry> {
    t.entries.iter().cloned().map(|e| match e {
        Entry::Answers { step, answers, .. } => Entry::Answers { step, answers, repeated: false },
        e => e,
    }).collect()
}

// ---- tests ----

#[test]
fn determinism_same_case_same_trace() {
    let (r1, t1) = play(&mut Rule { last: false }, Limits::default());
    let (r2, t2) = play(&mut Rule { last: false }, Limits::default());
    assert_eq!(r1.ended, Ending::Done);
    assert_eq!(r1.steps, HORIZON as usize);
    assert_eq!(t1, t2);
    assert_eq!(t1.to_jsonl(), t2.to_jsonl());
    assert_eq!(r1.outcome, r2.outcome);
}

#[test]
fn step_limit_ends_the_run() {
    let (r, t) = play(&mut Rule { last: false }, Limits { steps: Some(2) });
    assert_eq!((r.ended, r.steps), (Ending::StepLimit, 2));
    assert_eq!(t.ended(), Some((Ending::StepLimit, 2, None)));
}

#[test]
fn every_malformed_answer_class_fails() {
    type Mut = Box<dyn Fn(&mut Answers)>;
    let cases: Vec<(&str, Mut)> = vec![
        ("unknown id", Box::new(|a| a[1].0 = "nope".into())),
        ("ids out of order", Box::new(|a| a.swap(0, 1))),
        ("too few answers", Box::new(|a| { a.pop(); })),
        ("too many answers", Box::new(|a| a.push(("extra".into(), Answer::Bool { p: 0.5 })))),
        ("wrong variant", Box::new(|a| a[1].1 = Answer::Score { level: 0, probs: vec![1.0] })),
        ("choice probs length", Box::new(|a| a[0].1 = Answer::Choice { pick: 0, probs: vec![1.0] })),
        ("subset probs length", Box::new(|a| a[2].1 = Answer::Subset { probs: vec![0.5; 3] })),
        ("score probs length", Box::new(|a| a[3].1 = Answer::Score { level: 0, probs: vec![1.0] })),
        ("nan bool", Box::new(|a| a[1].1 = Answer::Bool { p: f32::NAN })),
        ("inf bool", Box::new(|a| a[1].1 = Answer::Bool { p: f32::INFINITY })),
        ("bool above 1", Box::new(|a| a[1].1 = Answer::Bool { p: 1.5 })),
        ("bool below 0", Box::new(|a| a[1].1 = Answer::Bool { p: -0.1 })),
        ("subset above 1", Box::new(|a| a[2].1 = Answer::Subset { probs: vec![0.5, 0.5, 0.5, 1.5] })),
        ("choice not normalised", Box::new(|a| {
            if let Answer::Choice { probs, .. } = &mut a[0].1 { probs[0] = 0.5; }
        })),
        ("choice prob negative", Box::new(|a| {
            if let Answer::Choice { probs, .. } = &mut a[0].1 { probs[0] = -1.0; probs[1] = 2.0; }
        })),
        ("pick out of range", Box::new(|a| {
            if let Answer::Choice { pick, .. } = &mut a[0].1 { *pick = 9; }
        })),
        ("level out of range", Box::new(|a| a[3].1 = Answer::Score { level: 3, probs: vec![1.0, 0.0, 0.0] })),
        ("score prob nan", Box::new(|a| a[3].1 = Answer::Score { level: 0, probs: vec![f32::NAN, 0.0, 0.0] })),
    ];
    for (what, f) in cases {
        let (r, t) = play(&mut Corrupt(f), Limits::default());
        assert_eq!(r.ended, Ending::Failed, "{what}");
        assert!(r.error.is_some(), "{what}");
        assert_eq!(r.steps, 0, "{what}: the domain must not see malformed answers");
        assert_eq!(r.state, Walk.initial(&case()), "{what}");
        assert_eq!(t.ended().map(|e| e.0), Some(Ending::Failed), "{what}");
        assert!(!t.entries.iter().any(|e| matches!(e, Entry::Answers { .. })), "{what}");
    }
    // A choice within tolerance is accepted.
    let ok = Corrupt(Box::new(|a| {
        if let Answer::Choice { probs, .. } = &mut a[0].1 { probs[0] = 0.9995; }
    }));
    let mut ok = ok;
    assert_eq!(play(&mut ok, Limits::default()).0.ended, Ending::Done);
}

#[test]
fn decider_error_fails_the_run() {
    struct Broken;
    impl Decider<(i32, u32)> for Broken {
        fn name(&self) -> String { "broken".into() }
        fn decide(&mut self, _: &(i32, u32), _: &Questions) -> Result<Answers, EpisodeError> {
            Err(EpisodeError::Decider("boom".into()))
        }
    }
    let (r, _) = play(&mut Broken, Limits::default());
    assert_eq!(r.ended, Ending::Failed);
    assert!(r.error.unwrap().contains("boom"));
}

#[test]
fn option_contract_is_checked() {
    let o = |k: &str, c| Opt { key: k.into(), text: k.into(), class: c };
    let q = |options| vec![("q".to_string(), Question::Choice { prompt: String::new(), space: DIR, options })];
    let spaces = [DIR, MARK];
    assert!(validate_questions(&spaces, &q(vec![o("a", 0), o("b", 2)])).is_ok());
    assert!(validate_questions(&spaces, &q(vec![])).is_err(), "empty");
    assert!(validate_questions(&spaces, &q(vec![o("a", 0), o("a", 1)])).is_err(), "key repeated");
    assert!(validate_questions(&spaces, &q(vec![o("a", 1), o("b", 1)])).is_err(), "class repeated");
    assert!(validate_questions(&spaces, &q(vec![o("a", 3)])).is_err(), "class >= n");
    let other = Space { name: "other", n: 9 };
    let undeclared = vec![("q".to_string(), Question::Subset { prompt: String::new(), space: other, options: vec![o("a", 0)] })];
    assert!(validate_questions(&spaces, &undeclared).is_err(), "undeclared space");
    let dup = vec![
        ("q".to_string(), Question::Bool { prompt: String::new() }),
        ("q".to_string(), Question::Bool { prompt: String::new() }),
    ];
    assert!(validate_questions(&spaces, &dup).is_err(), "id repeated");
    let none = vec![("s".to_string(), Question::Score { prompt: String::new(), levels: 0 })];
    assert!(validate_questions(&spaces, &none).is_err(), "no levels");
}

/// A domain whose first question has repeated option classes.
struct BadOptions;
impl Domain for BadOptions {
    type Case = ();
    type State = ();
    type View = ();
    fn name(&self) -> &'static str { "bad" }
    fn version(&self) -> &'static str { "1" }
    fn spaces(&self) -> Vec<Space> { vec![DIR] }
    fn sample(&self, _: &mut dyn RngCore, _: Split) {}
    fn key(&self, _: &()) -> u64 { 0 }
    fn initial(&self, _: &()) {}
    fn questions(&self, _: &(), _: &()) -> Questions {
        let o = |k: &str| Opt { key: k.into(), text: k.into(), class: 0 };
        vec![("q".into(), Question::Choice { prompt: String::new(), space: DIR, options: vec![o("a"), o("b")] })]
    }
    fn transition(&self, _: &(), _: &(), _: &Answers) -> Result<(), EpisodeError> { Ok(()) }
    fn view(&self, _: &(), _: &()) {}
    fn outcome(&self, _: &(), _: &(), _: Ending) -> Outcome { Outcome { score: 0.0, facts: Value::Null } }
}
struct Never;
impl Decider<()> for Never {
    fn name(&self) -> String { "never".into() }
    fn decide(&mut self, _: &(), _: &Questions) -> Result<Answers, EpisodeError> { panic!("asked") }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "option contract")]
fn broken_options_panic_in_debug() {
    run(&BadOptions, &(), &mut Never, Limits::default(), &mut Trace::new());
}

#[test]
#[cfg(not(debug_assertions))]
fn broken_options_fail_in_release() {
    let r = run(&BadOptions, &(), &mut Never, Limits::default(), &mut Trace::new());
    assert_eq!(r.ended, Ending::Failed);
}

#[test]
fn jsonl_round_trip_is_identical() {
    let (_, t) = play(&mut Rule { last: true }, Limits { steps: Some(10) });
    let text = t.to_jsonl();
    let back = Trace::from_jsonl(&text, &Walk.spaces()).unwrap();
    assert_eq!(back, t);
    assert_eq!(back.to_jsonl(), text);
    // Through the writer and reader too.
    let mut buf = Vec::new();
    t.write_jsonl(&mut buf).unwrap();
    assert_eq!(buf, text.as_bytes());
    assert_eq!(Trace::read_jsonl(&buf[..], &Walk.spaces()).unwrap(), t);

    // Subset expansion on the wire, collapse in memory.
    let qs = t.entries.iter().find_map(|e| match e {
        Entry::Questions { questions, .. } => Some(questions),
        _ => None,
    }).unwrap();
    assert!(matches!(qs[2].1, Question::Subset { .. }));
    assert_eq!(qs.len(), 4);
    assert!(text.contains("\"marks/o1\"") && text.contains("\"marks/o4\""));
    // An unknown space is refused rather than invented.
    assert!(Trace::from_jsonl(&text, &[DIR]).is_err());
}

#[test]
fn trace_has_switch_field_names_and_shapes() {
    let (_, t) = play(&mut Rule { last: true }, Limits { steps: Some(1) });
    let lines: Vec<Value> = t.to_jsonl().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let keys = |v: &Value| -> Vec<String> {
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };
    let of = |ty: &str| lines.iter().find(|l| l["type"] == ty).unwrap_or_else(|| panic!("no {ty}"));

    let start = of("start");
    assert_eq!(keys(start), ["case", "definition", "domain", "limits", "model", "type", "version"]);
    assert_eq!(start["domain"], "walk");
    assert_eq!(start["version"], "1");
    assert_eq!(start["model"], "rule-last");
    assert!(start["definition"].as_str().unwrap().len() == 16);
    assert_eq!(serde_json::from_str::<Value>(start["case"].as_str().unwrap()).unwrap(), json!({"start": 0, "seed": 7}));
    assert_eq!(keys(&start["limits"]), ["steps", "windowShare"]);
    assert_eq!(start["limits"]["steps"], 1);
    assert_eq!(start["limits"]["windowShare"], 1.0);

    let state = of("state");
    assert_eq!(keys(state), ["state", "step", "type"]);
    assert_eq!(state["step"], 0);
    assert!(state["state"].is_object());

    let q = of("questions");
    assert_eq!(keys(q), ["questions", "step", "type"]);
    let qs = &q["questions"];
    let mut ids: Vec<&String> = qs.as_object().unwrap().keys().collect();
    ids.sort();
    assert_eq!(ids, ["bonus", "boost", "dir", "marks/o1", "marks/o2", "marks/o3", "marks/o4"]);
    assert_eq!(qs["dir"]["data"]["index"], 0);
    assert_eq!(qs["boost"]["data"]["index"], 1);
    assert_eq!(qs["marks/o3"]["data"]["subset"]["index"], 2);
    assert_eq!(qs["marks/o3"]["data"]["subset"]["option"], 2);
    assert_eq!(qs["bonus"]["data"]["index"], 3);
    // choice: labels, option text, data.choices
    assert_eq!(qs["dir"]["type"], "choice");
    assert_eq!(qs["dir"]["instructions"], "where to?");
    assert_eq!(qs["dir"]["criteria"], json!({"o1": "go left", "o2": "go stay", "o3": "go right"}));
    assert_eq!(qs["dir"]["data"]["choices"], json!({"o1": {"key": "left", "class": 0}, "o2": {"key": "stay", "class": 1}, "o3": {"key": "right", "class": 2}}));
    // bool
    assert_eq!(qs["boost"]["type"], "bool");
    assert_eq!(keys(&qs["boost"]["criteria"]), ["false", "true"]);
    assert!(qs["boost"]["instructions"].is_string());
    // subset: one bool per option
    for i in 1..=4 {
        let b = &qs[format!("marks/o{i}")];
        assert_eq!(b["type"], "bool");
        assert!(b["criteria"]["true"].is_string() && b["criteria"]["false"].is_string());
    }
    // score: one criterion per level
    assert_eq!(qs["bonus"]["type"], "score");
    assert_eq!(qs["bonus"]["criteria"].as_array().unwrap().len(), 3);

    let a = of("answers");
    assert_eq!(keys(a), ["answers", "step", "type"]);
    let an = &a["answers"];
    assert_eq!(keys(&an["dir"]), ["choice", "confidence", "probabilities", "type"]);
    assert_eq!(an["dir"]["choice"], "o3");
    assert_eq!(an["dir"]["probabilities"], json!({"o1": 0.0, "o2": 0.0, "o3": 1.0}));
    assert_eq!(an["dir"]["confidence"], 1.0);
    assert_eq!(an["boost"], json!({"type": "bool", "probability": 0.9f32 as f64}));
    assert_eq!(an["marks/o1"]["type"], "bool");
    assert!(an["marks/o1"]["probability"].is_number());
    assert_eq!(an["bonus"]["type"], "score");
    assert_eq!(an["bonus"]["score"], 2);
    assert!(an["bonus"]["confidence"].is_number());
    assert!(a.get("repeated").is_none());

    let ended = lines.last().unwrap();
    assert_eq!(keys(ended), ["ended", "error", "steps", "type"]);
    assert_eq!(ended["ended"], "step limit");
    assert_eq!(ended["steps"], 1);
    assert!(ended["error"].is_null());

    let (_, failed) = play(&mut Corrupt(Box::new(|a| a[1].1 = Answer::Bool { p: 2.0 })), Limits::default());
    let last: Value = serde_json::from_str(failed.to_jsonl().lines().last().unwrap()).unwrap();
    assert_eq!(last["ended"], "failed");
    assert!(last["error"].is_string());
}

#[test]
fn replay_without_fork_reproduces_the_run() {
    let (r, t) = play(&mut Rule { last: true }, Limits::default());
    let (r2, t2) = replay(&Walk, &t, None).unwrap();
    assert_eq!(r2.state, r.state);
    assert_eq!((r2.ended, r2.steps, &r2.outcome), (r.ended, r.steps, &r.outcome));
    assert_eq!(unrepeated(&t2), unrepeated(&t));
    let answers: Vec<bool> = t2.entries.iter().filter_map(|e| match e {
        Entry::Answers { repeated, .. } => Some(*repeated),
        _ => None,
    }).collect();
    assert_eq!(answers.len(), HORIZON as usize);
    assert!(answers.iter().all(|&r| r));
    // The replayed trace itself round-trips and replays.
    let again = Trace::from_jsonl(&t2.to_jsonl(), &Walk.spaces()).unwrap();
    assert_eq!(again, t2);
    assert_eq!(replay(&Walk, &again, None).unwrap().1, t2);
}

#[test]
fn replay_reproduces_a_failed_run() {
    let (r, t) = play(&mut Corrupt(Box::new(|a| a[1].1 = Answer::Bool { p: 2.0 })), Limits::default());
    let (r2, t2) = replay(&Walk, &t, None).unwrap();
    assert_eq!((r2.ended, r2.error), (Ending::Failed, r.error));
    assert_eq!(t2.ended(), t.ended());
}

#[test]
fn fork_diverges_after_the_fork_step_only() {
    let (r, t) = play(&mut Rule { last: false }, Limits::default());
    let mut other = Rule { last: true };
    let (rf, tf) = replay(&Walk, &t, Some((2, &mut other))).unwrap();

    let step_of = |e: &Entry| match e {
        Entry::State { step, .. } | Entry::Questions { step, .. } | Entry::Answers { step, .. } => Some(*step),
        _ => None,
    };
    // Matches the source through the state and questions of step 2.
    for (a, b) in unrepeated(&tf).iter().zip(unrepeated(&t).iter()) {
        let Some(s) = step_of(a) else { continue };
        let before = match a {
            Entry::Answers { .. } => s < 2,
            _ => s <= 2,
        };
        if before { assert_eq!(a, b); }
    }
    // Answers before the fork are repeated, from the fork on they are not.
    for e in &tf.entries {
        if let Entry::Answers { step, repeated, .. } = e {
            assert_eq!(*repeated, *step < 2, "step {step}");
        }
    }
    // Step 2's answers differ, and so does everything after.
    let answers_at = |t: &Trace, n: usize| t.entries.iter().find_map(|e| match e {
        Entry::Answers { step, answers, .. } if *step == n => Some(answers.clone()),
        _ => None,
    }).unwrap();
    assert_ne!(answers_at(&tf, 2), answers_at(&t, 2));
    assert_eq!(answers_at(&tf, 1), answers_at(&t, 1));
    assert_ne!(rf.state, r.state);
    assert_eq!(rf.steps, HORIZON as usize);
    assert_eq!(tf.start().unwrap().model, "rule-last");
    let state_at = |t: &Trace, n: usize| t.entries.iter().find_map(|e| match e {
        Entry::State { step, state } if *step == n => Some(state.clone()),
        _ => None,
    }).unwrap();
    assert_eq!(state_at(&tf, 2), state_at(&t, 2));
    assert_ne!(state_at(&tf, 3), state_at(&t, 3));
}

#[test]
fn replay_detects_a_changed_state() {
    let (_, mut t) = play(&mut Rule { last: false }, Limits::default());
    for e in &mut t.entries {
        if let Entry::State { step: 2, state } = e {
            state["pos"] = json!(99);
        }
    }
    let err = replay(&Walk, &t, None).err().expect("mismatch");
    assert!(err.to_string().contains("step 2"), "{err}");
    // Wrong domain version is refused too.
    let (_, mut t) = play(&mut Rule { last: false }, Limits::default());
    if let Entry::Start(s) = &mut t.entries[0] { s.version = "2".into(); }
    assert!(replay(&Walk, &t, None).is_err());
}

// ---- OneShot parity ----

fn oneshot_parity<T: Task>(task: T, what: &str) {
    let os = OneShot::new(task);
    let n = os.space().n;
    let spaces = os.spaces();
    for i in 0..50u64 {
        let split = if i % 2 == 0 { Split::Train } else { Split::Eval };
        let case = OneShotCase { seed: 1000 + i, split: split.into() };
        let p = os.problem(&case);
        let target = os.task().target(&p);
        let tokens = os.task().encode(&p);

        struct Fixed(u32);
        impl Decider<Vec<u32>> for Fixed {
            fn name(&self) -> String { "fixed".into() }
            fn decide(&mut self, _: &Vec<u32>, qs: &Questions) -> Result<Answers, EpisodeError> {
                let Question::Choice { options, .. } = &qs[0].1 else { panic!("not a choice") };
                let pick = options.iter().position(|o| o.class == self.0).unwrap();
                let probs = (0..options.len()).map(|j| (j == pick) as u32 as f32).collect();
                Ok(vec![(qs[0].0.clone(), Answer::Choice { pick, probs })])
            }
        }
        let mut trace = Trace::new();
        let r = run(&os, &case, &mut Fixed(target), Limits::default(), &mut trace);
        assert_eq!((r.ended, r.steps), (Ending::Done, 1), "{what} #{i}");
        assert_eq!(r.outcome.score, 1.0, "{what} #{i}");
        assert_eq!(os.view(&case, &r.state), tokens, "{what} #{i}: view is encode");

        let wrong = (target + 1) % n;
        let r = run(&os, &case, &mut Fixed(wrong), Limits::default(), &mut Trace::new());
        assert_eq!(r.outcome.score, os.task().check(&p, wrong), "{what} #{i}");

        if i == 0 {
            // One Choice over all classes, and the case is the seed and split.
            let Some(Entry::Questions { questions, .. }) = trace.entries.iter().find(|e| matches!(e, Entry::Questions { .. })) else { panic!() };
            assert!(matches!(&questions[0].1, Question::Choice { options, .. } if options.len() == n as usize));
            assert_eq!(trace.start().unwrap().case, json!({"seed": 1000, "split": "Train"}));
            let back = Trace::from_jsonl(&trace.to_jsonl(), &spaces).unwrap();
            assert_eq!(back, trace);
            let (r2, t2) = replay(&os, &trace, None).unwrap();
            assert_eq!(r2.outcome.score, 1.0);
            assert_eq!(unrepeated(&t2), unrepeated(&trace));
        }
    }
}

#[test]
fn oneshot_addition() {
    oneshot_parity(modgrad_tasks::tasks::addition::AdditionTask::new(1, 6, 7), "addition");
}

#[test]
fn oneshot_maze() {
    oneshot_parity(modgrad_tasks::tasks::maze::MazeTask::new(4), "maze");
}

#[test]
fn oneshot_sudoku() {
    oneshot_parity(modgrad_tasks::tasks::sudoku::SudokuTask::new(30, 60, 60), "sudoku");
}

#[test]
fn oneshot_chess() {
    use modgrad_tasks::tasks::chess::{ChessData, ChessHead, ChessTask};
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/data/lichess_eval_3M.jsonl");
    if !std::path::Path::new(path).exists() {
        eprintln!("skipping: {path} is missing");
        return;
    }
    let data = Arc::new(ChessData::load(path, 20_000).unwrap());
    for head in [ChessHead::Move, ChessHead::Value] {
        oneshot_parity(ChessTask { data: data.clone(), head }, "chess");
    }
}

/// The real data file is optional; this fixture (random-walk positions in the
/// Lichess eval format) keeps the chess task covered without it.
#[test]
fn oneshot_chess_fixture() {
    use modgrad_chess::shakmaty::{fen::Fen, CastlingMode, Chess, EnPassantMode, Position};
    use modgrad_tasks::tasks::chess::{ChessData, ChessHead, ChessTask};
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let mut rows = Vec::new();
    for _ in 0..300 {
        let mut pos = Chess::default();
        for _ in 0..rng.random_range(2..30) {
            let moves = pos.legal_moves();
            if moves.is_empty() { break; }
            let m = moves[rng.random_range(0..moves.len())].clone();
            pos.play_unchecked(m);
        }
        let moves = pos.legal_moves();
        if moves.is_empty() { continue; }
        let fen = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
        let fen4: Vec<&str> = fen.split_whitespace().take(4).collect();
        let uci = moves[0].to_uci(CastlingMode::Standard).to_string();
        let cp = rng.random_range(-300..300);
        rows.push(json!({"fen": fen4.join(" "), "evals": [{"depth": 20, "pvs": [{"cp": cp, "line": uci}]}]}).to_string());
    }
    let path = std::env::temp_dir().join(format!("episode_chess_fixture_{}.jsonl", std::process::id()));
    std::fs::write(&path, rows.join("\n")).unwrap();
    let data = Arc::new(ChessData::load(path.to_str().unwrap(), usize::MAX).unwrap());
    std::fs::remove_file(&path).ok();
    assert!(!data.train.is_empty() && !data.eval.is_empty());
    for head in [ChessHead::Move, ChessHead::Value] {
        oneshot_parity(ChessTask { data: data.clone(), head }, "chess fixture");
    }
}

/// Order comes from explicit indices: ids that sort against insertion order,
/// 12 options (o10 sorts before o2 as text), answers in question order.
#[test]
fn order_survives_the_round_trip() {
    const BIG: Space = Space { name: "big", n: 12 };
    struct Wide;
    impl Domain for Wide {
        type Case = ();
        type State = u32;
        type View = ();
        fn name(&self) -> &'static str { "wide" }
        fn version(&self) -> &'static str { "1" }
        fn spaces(&self) -> Vec<Space> { vec![BIG] }
        fn sample(&self, _: &mut dyn RngCore, _: Split) {}
        fn key(&self, _: &()) -> u64 { 0 }
        fn initial(&self, _: &()) -> u32 { 0 }
        fn questions(&self, _: &(), s: &u32) -> Questions {
            if *s > 0 { return vec![]; }
            // Reverse key order, classes shuffled, so no sort order matches.
            let opts = || -> Vec<Opt> {
                (0..12u32).map(|i| Opt { key: format!("k{}", 11 - i), text: format!("t{i}"), class: (i * 5) % 12 }).collect()
            };
            vec![
                ("z".into(), Question::Choice { prompt: "z".into(), space: BIG, options: opts() }),
                ("m".into(), Question::Bool { prompt: "m".into() }),
                ("b".into(), Question::Subset { prompt: "b".into(), space: BIG, options: opts() }),
                ("a".into(), Question::Score { prompt: "a".into(), levels: 11 }),
                ("y".into(), Question::Subset { prompt: "y".into(), space: BIG, options: opts() }),
            ]
        }
        fn transition(&self, _: &(), s: &u32, _: &Answers) -> Result<u32, EpisodeError> { Ok(s + 1) }
        fn view(&self, _: &(), _: &u32) {}
        fn outcome(&self, _: &(), _: &u32, _: Ending) -> Outcome { Outcome { score: 1.0, facts: Value::Null } }
    }
    struct Odd;
    impl Decider<()> for Odd {
        fn name(&self) -> String { "odd".into() }
        fn decide(&mut self, _: &(), qs: &Questions) -> Result<Answers, EpisodeError> {
            // Distinct probabilities per position, so any reordering shows.
            Ok(qs.iter().map(|(id, q)| (id.clone(), match q {
                Question::Bool { .. } => Answer::Bool { p: 0.3 },
                Question::Choice { options, .. } => {
                    let n = options.len();
                    let mut probs: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
                    let sum: f32 = probs.iter().sum();
                    probs.iter_mut().for_each(|p| *p /= sum);
                    Answer::Choice { pick: 10, probs }
                }
                Question::Subset { options, .. } => Answer::Subset {
                    probs: (0..options.len()).map(|i| i as f32 / 16.0).collect(),
                },
                Question::Score { levels, .. } => {
                    let mut probs = vec![0.0; *levels as usize];
                    probs[9] = 1.0;
                    Answer::Score { level: 9, probs }
                }
            })).collect())
        }
    }
    let mut t = Trace::new();
    let r = run(&Wide, &(), &mut Odd, Limits::default(), &mut t);
    assert_eq!(r.ended, Ending::Done);
    let text = t.to_jsonl();
    let back = Trace::from_jsonl(&text, &Wide.spaces()).unwrap();
    assert_eq!(back, t);
    assert_eq!(back.to_jsonl(), text);
    let Some(Entry::Questions { questions, .. }) = back.entries.iter().find(|e| matches!(e, Entry::Questions { .. })) else { panic!() };
    let ids: Vec<&str> = questions.iter().map(|(i, _)| i.as_str()).collect();
    assert_eq!(ids, ["z", "m", "b", "a", "y"]);
    let Question::Choice { options, .. } = &questions[0].1 else { panic!() };
    assert_eq!(options[9].text, "t9");
    assert_eq!(options[10].text, "t10");
    assert_eq!(replay(&Wide, &back, None).unwrap().1.entries.len(), t.entries.len());
}
