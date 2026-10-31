//! Traces: the in-memory entry list and its JSONL form in switch's schema
//! (`switch/src/core/trace.ts`), one entry per line.
//!
//! Mapping of questions and answers to switch's three shapes:
//!
//! * `Bool` -> `bool`; `Score` -> `score` with one criterion per level.
//! * `Choice` -> `choice` with labels `o1..oN`, `criteria` = option text,
//!   `data.choices = {label: {key, class}}`, `data.space = {name, n}`.
//! * `Subset` -> one `bool` per option, ids `<id>/<label>`, each with
//!   `data.subset` naming the parent so the reader can collapse them.
//!
//! Extensions switch does not know (its zod parse strips them): a `score`
//! answer also carries `probabilities` (array by level), so a trace
//! round-trips exactly; `start.case` is the case as JSON *text*.
//!
//! Order is explicit, never taken from JSON object order (without serde_json's
//! `preserve_order` objects are sorted by key): every question's `data.index`
//! is its position in [`Questions`]; a Subset's bools carry the parent's
//! `data.subset.index` and their own `data.subset.option`; Choice options are
//! ordered by label number; answers follow the order of their questions.
//!
//! The reader needs the domain's [`Space`]s to turn space names back into
//! `&'static str` spaces.

use super::{Answer, Answers, Ending, EpisodeError, Limits, Opt, Question, Questions, Space};
use serde_json::{json, Map, Number, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};

/// The first entry of a trace: what ran.
#[derive(Clone, Debug, PartialEq)]
pub struct Start {
    pub domain: String,
    pub version: String,
    /// See [`super::definition_hash`].
    pub definition: String,
    /// The case as JSON; written as JSON text.
    pub case: Value,
    /// The decider's name.
    pub model: String,
    pub limits: Limits,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Start(Start),
    /// The state after `step` steps; step 0 is the initial state.
    State { step: usize, state: Value },
    /// Written before the decider is asked.
    Questions { step: usize, questions: Questions },
    /// `repeated`: taken from a recorded trace, no decider was asked.
    Answers { step: usize, answers: Answers, repeated: bool },
    /// The last entry of a run.
    Ended { ended: Ending, steps: usize, error: Option<String> },
    Note { message: String },
}

/// A run as a list of entries, in the order they were written.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    pub entries: Vec<Entry>,
}

impl Trace {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, e: Entry) {
        self.entries.push(e);
    }
    pub fn start(&self) -> Option<&Start> {
        match self.entries.first() {
            Some(Entry::Start(s)) => Some(s),
            _ => None,
        }
    }
    /// The `ended` entry, if the run wrote one.
    pub fn ended(&self) -> Option<(Ending, usize, Option<&str>)> {
        self.entries.iter().rev().find_map(|e| match e {
            Entry::Ended { ended, steps, error } => Some((*ended, *steps, error.as_deref())),
            _ => None,
        })
    }

    pub fn write_jsonl<W: Write>(&self, w: &mut W) -> Result<(), EpisodeError> {
        for e in &self.entries {
            writeln!(w, "{}", entry_to_json(e)).map_err(|e| EpisodeError::Trace(format!("write: {e}")))?;
        }
        Ok(())
    }
    pub fn to_jsonl(&self) -> String {
        self.entries.iter().map(|e| entry_to_json(e).to_string() + "\n").collect()
    }
    pub fn read_jsonl<R: BufRead>(r: R, spaces: &[Space]) -> Result<Self, EpisodeError> {
        let mut text = String::new();
        for line in r.lines() {
            text.push_str(&line.map_err(|e| EpisodeError::Trace(format!("read: {e}")))?);
            text.push('\n');
        }
        Self::from_jsonl(&text, spaces)
    }
    pub fn from_jsonl(text: &str, spaces: &[Space]) -> Result<Self, EpisodeError> {
        let mut out = Trace::new();
        let mut last_qs: Option<(usize, Questions)> = None;
        for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).map_err(|e| terr(format!("line {}: {e}", i + 1)))?;
            let e = entry_from_json(&v, spaces, &last_qs).map_err(|e| terr(format!("line {}: {e}", i + 1)))?;
            if let Entry::Questions { step, questions } = &e {
                last_qs = Some((*step, questions.clone()));
            }
            out.push(e);
        }
        Ok(out)
    }
}

fn terr(m: impl Into<String>) -> EpisodeError {
    EpisodeError::Trace(m.into())
}

fn num(x: f32) -> Value {
    Number::from_f64(x as f64).map_or(Value::Null, Value::Number)
}

fn label(i: usize) -> String {
    format!("o{}", i + 1)
}

fn max_of(ps: &[f32]) -> f32 {
    ps.iter().copied().fold(0.0, f32::max)
}

fn space_json(s: &Space) -> Value {
    json!({ "name": s.name, "n": s.n })
}

fn options_choice_json(options: &[Opt]) -> (Map<String, Value>, Map<String, Value>) {
    let mut criteria = Map::new();
    let mut choices = Map::new();
    for (i, o) in options.iter().enumerate() {
        criteria.insert(label(i), Value::String(o.text.clone()));
        choices.insert(label(i), json!({ "key": o.key, "class": o.class }));
    }
    (criteria, choices)
}

fn questions_to_json(qs: &Questions) -> Value {
    let mut m = Map::new();
    for (index, (id, q)) in qs.iter().enumerate() {
        match q {
            Question::Bool { prompt } => {
                m.insert(id.clone(), json!({
                    "type": "bool", "instructions": prompt,
                    "criteria": { "true": "true", "false": "false" },
                    "data": { "index": index },
                }));
            }
            Question::Choice { prompt, space, options } => {
                let (criteria, choices) = options_choice_json(options);
                m.insert(id.clone(), json!({
                    "type": "choice", "instructions": prompt, "criteria": criteria,
                    "data": { "index": index, "choices": choices, "space": space_json(space) },
                }));
            }
            Question::Subset { prompt, space, options } => {
                for (i, o) in options.iter().enumerate() {
                    m.insert(format!("{id}/{}", label(i)), json!({
                        "type": "bool",
                        "instructions": format!("{prompt}: {}", o.text),
                        "criteria": { "true": o.text, "false": format!("not {}", o.text) },
                        "data": { "subset": {
                            "id": id, "index": index, "option": i, "prompt": prompt, "space": space_json(space),
                            "label": label(i), "key": o.key, "class": o.class, "text": o.text,
                        } },
                    }));
                }
            }
            Question::Score { prompt, levels } => {
                m.insert(id.clone(), json!({
                    "type": "score", "instructions": prompt,
                    "criteria": (0..*levels).map(|l| l.to_string()).collect::<Vec<_>>(),
                    "data": { "index": index, "levels": levels },
                }));
            }
        }
    }
    Value::Object(m)
}

fn answers_to_json(answers: &Answers) -> Value {
    let mut m = Map::new();
    for (id, a) in answers {
        match a {
            Answer::Bool { p } => {
                m.insert(id.clone(), json!({ "type": "bool", "probability": num(*p) }));
            }
            Answer::Choice { pick, probs } => {
                let by_label: Map<String, Value> =
                    probs.iter().enumerate().map(|(i, p)| (label(i), num(*p))).collect();
                m.insert(id.clone(), json!({
                    "type": "choice", "choice": label(*pick),
                    "probabilities": by_label, "confidence": num(max_of(probs)),
                }));
            }
            Answer::Subset { probs } => {
                for (i, p) in probs.iter().enumerate() {
                    m.insert(format!("{id}/{}", label(i)), json!({ "type": "bool", "probability": num(*p) }));
                }
            }
            Answer::Score { level, probs } => {
                let ps: Vec<Value> = probs.iter().map(|p| num(*p)).collect();
                m.insert(id.clone(), json!({
                    "type": "score", "score": level,
                    "confidence": num(max_of(probs)), "probabilities": ps,
                }));
            }
        }
    }
    Value::Object(m)
}

pub(crate) fn entry_to_json(e: &Entry) -> Value {
    match e {
        Entry::Start(s) => {
            let mut limits = Map::new();
            if let Some(n) = s.limits.steps {
                limits.insert("steps".into(), json!(n));
            }
            limits.insert("windowShare".into(), json!(1.0));
            json!({
                "type": "start", "domain": s.domain, "version": s.version,
                "definition": s.definition, "case": s.case.to_string(),
                "model": s.model, "limits": limits,
            })
        }
        Entry::State { step, state } => json!({ "type": "state", "step": step, "state": state }),
        Entry::Questions { step, questions } => {
            json!({ "type": "questions", "step": step, "questions": questions_to_json(questions) })
        }
        Entry::Answers { step, answers, repeated } => {
            let mut v = json!({ "type": "answers", "step": step, "answers": answers_to_json(answers) });
            if *repeated {
                v["repeated"] = Value::Bool(true);
            }
            v
        }
        Entry::Ended { ended, steps, error } => {
            json!({ "type": "ended", "ended": ended.as_str(), "steps": steps, "error": error })
        }
        Entry::Note { message } => json!({ "type": "note", "message": message }),
    }
}

// ---- reading ----

type R<T> = Result<T, String>;

fn obj(v: &Value) -> R<&Map<String, Value>> {
    v.as_object().ok_or_else(|| "expected an object".to_string())
}
fn field<'a>(m: &'a Map<String, Value>, k: &str) -> R<&'a Value> {
    m.get(k).ok_or_else(|| format!("missing field {k:?}"))
}
fn str_of<'a>(m: &'a Map<String, Value>, k: &str) -> R<&'a str> {
    field(m, k)?.as_str().ok_or_else(|| format!("field {k:?} is not a string"))
}
fn u64_of(m: &Map<String, Value>, k: &str) -> R<u64> {
    field(m, k)?.as_u64().ok_or_else(|| format!("field {k:?} is not a non-negative integer"))
}
fn f32_of(m: &Map<String, Value>, k: &str) -> R<f32> {
    field(m, k)?.as_f64().map(|x| x as f32).ok_or_else(|| format!("field {k:?} is not a number"))
}

fn space_from(v: &Value, spaces: &[Space]) -> R<Space> {
    let m = obj(v)?;
    let (name, n) = (str_of(m, "name")?, u64_of(m, "n")?);
    spaces
        .iter()
        .find(|s| s.name == name && s.n as u64 == n)
        .copied()
        .ok_or_else(|| format!("space {name}[{n}] is not among the domain's spaces"))
}

fn opt_from(m: &Map<String, Value>, text: &str) -> R<Opt> {
    Ok(Opt { key: str_of(m, "key")?.to_string(), text: text.to_string(), class: u64_of(m, "class")? as u32 })
}

/// The number `n` of a label `o<n>`, zero-based.
fn label_index(l: &str) -> R<usize> {
    l.strip_prefix('o')
        .and_then(|n| n.parse::<usize>().ok())
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| format!("label {l:?} is not o<n>"))
}

fn questions_from_json(v: &Value, spaces: &[Space]) -> R<Questions> {
    // (question index, id, question, subset option indices)
    let mut out: Vec<(usize, String, Question, Vec<usize>)> = Vec::new();
    let mut subset_at: HashMap<String, usize> = HashMap::new();
    for (id, q) in obj(v)? {
        let q = obj(q)?;
        let prompt = str_of(q, "instructions")?;
        let data = q.get("data").and_then(Value::as_object);
        let index = |d: Option<&Map<String, Value>>| -> R<usize> {
            Ok(u64_of(d.ok_or_else(|| format!("{id}: no data"))?, "index")? as usize)
        };
        match str_of(q, "type")? {
            "bool" => {
                if let Some(sub) = data.and_then(|d| d.get("subset")) {
                    let sub = obj(sub)?;
                    let parent = str_of(sub, "id")?.to_string();
                    let opt = opt_from(sub, str_of(sub, "text")?)?;
                    let at = u64_of(sub, "option")? as usize;
                    if let Some(&ix) = subset_at.get(&parent) {
                        if let Question::Subset { options, .. } = &mut out[ix].2 {
                            options.push(opt);
                        }
                        out[ix].3.push(at);
                    } else {
                        subset_at.insert(parent.clone(), out.len());
                        out.push((u64_of(sub, "index")? as usize, parent, Question::Subset {
                            prompt: str_of(sub, "prompt")?.to_string(),
                            space: space_from(field(sub, "space")?, spaces)?,
                            options: vec![opt],
                        }, vec![at]));
                    }
                } else {
                    out.push((index(data)?, id.clone(), Question::Bool { prompt: prompt.to_string() }, vec![]));
                }
            }
            "choice" => {
                let d = data.ok_or_else(|| format!("{id}: choice without data"))?;
                let choices = obj(field(d, "choices")?)?;
                let mut labelled = Vec::new();
                for (lab, text) in obj(field(q, "criteria")?)? {
                    let text = text.as_str().ok_or_else(|| format!("{id}: criterion {lab} is not text"))?;
                    let c = choices.get(lab).ok_or_else(|| format!("{id}: no data for {lab}"))?;
                    labelled.push((label_index(lab)?, opt_from(obj(c)?, text)?));
                }
                labelled.sort_by_key(|(i, _)| *i);
                out.push((index(data)?, id.clone(), Question::Choice {
                    prompt: prompt.to_string(),
                    space: space_from(field(d, "space")?, spaces)?,
                    options: labelled.into_iter().map(|(_, o)| o).collect(),
                }, vec![]));
            }
            "score" => {
                let levels = field(q, "criteria")?.as_array().ok_or_else(|| format!("{id}: criteria not a list"))?.len();
                out.push((index(data)?, id.clone(), Question::Score { prompt: prompt.to_string(), levels: levels as u32 }, vec![]));
            }
            t => return Err(format!("{id}: unknown question type {t:?}")),
        }
    }
    for (_, _, q, at) in &mut out {
        if let Question::Subset { options, .. } = q {
            let mut paired: Vec<(usize, Opt)> = at.iter().copied().zip(std::mem::take(options)).collect();
            paired.sort_by_key(|(i, _)| *i);
            *options = paired.into_iter().map(|(_, o)| o).collect();
        }
    }
    out.sort_by_key(|(i, ..)| *i);
    Ok(out.into_iter().map(|(_, id, q, _)| (id, q)).collect())
}

fn answers_from_json(v: &Value, qs: &Questions) -> R<Answers> {
    let m = obj(v)?;
    let get = |id: &str| -> R<&Map<String, Value>> { obj(m.get(id).ok_or_else(|| format!("no answer for {id:?}"))?) };
    let mut out = Answers::new();
    for (id, q) in qs {
        let a = match q {
            Question::Bool { .. } => Answer::Bool { p: f32_of(get(id)?, "probability")? },
            Question::Choice { options, .. } => {
                let a = get(id)?;
                let pick_label = str_of(a, "choice")?;
                let pick = label_index(pick_label)
                    .ok()
                    .filter(|&i| i < options.len())
                    .ok_or_else(|| format!("{id}: label {pick_label:?} is none of the options"))?;
                let by_label = obj(field(a, "probabilities")?)?;
                let probs = (0..options.len())
                    .map(|i| f32_of(by_label, &label(i)))
                    .collect::<R<Vec<f32>>>()?;
                Answer::Choice { pick, probs }
            }
            Question::Subset { options, .. } => {
                let probs = (0..options.len())
                    .map(|i| f32_of(get(&format!("{id}/{}", label(i)))?, "probability"))
                    .collect::<R<Vec<f32>>>()?;
                Answer::Subset { probs }
            }
            Question::Score { levels, .. } => {
                let a = get(id)?;
                let level = u64_of(a, "score")? as u32;
                let probs = match a.get("probabilities").and_then(Value::as_array) {
                    Some(ps) => ps
                        .iter()
                        .map(|p| p.as_f64().map(|x| x as f32).ok_or_else(|| format!("{id}: bad probability")))
                        .collect::<R<Vec<f32>>>()?,
                    // A trace without the extension: one-hot at the level.
                    None => (0..*levels).map(|l| (l == level) as u32 as f32).collect(),
                };
                Answer::Score { level, probs }
            }
        };
        out.push((id.clone(), a));
    }
    Ok(out)
}

fn entry_from_json(v: &Value, spaces: &[Space], last_qs: &Option<(usize, Questions)>) -> R<Entry> {
    let m = obj(v)?;
    Ok(match str_of(m, "type")? {
        "start" => {
            let lim = obj(field(m, "limits")?)?;
            let case_text = str_of(m, "case")?;
            Entry::Start(Start {
                domain: str_of(m, "domain")?.into(),
                version: str_of(m, "version")?.into(),
                definition: str_of(m, "definition")?.into(),
                case: serde_json::from_str(case_text).map_err(|e| format!("case: {e}"))?,
                model: str_of(m, "model")?.into(),
                limits: Limits { steps: lim.get("steps").and_then(Value::as_u64).map(|n| n as usize) },
            })
        }
        "state" => Entry::State { step: u64_of(m, "step")? as usize, state: field(m, "state")?.clone() },
        "questions" => Entry::Questions {
            step: u64_of(m, "step")? as usize,
            questions: questions_from_json(field(m, "questions")?, spaces)?,
        },
        "answers" => {
            let step = u64_of(m, "step")? as usize;
            let qs = match last_qs {
                Some((s, qs)) if *s == step => qs,
                _ => return Err(format!("answers of step {step} without its questions before")),
            };
            Entry::Answers {
                step,
                answers: answers_from_json(field(m, "answers")?, qs)?,
                repeated: m.get("repeated").and_then(Value::as_bool).unwrap_or(false),
            }
        }
        "ended" => Entry::Ended {
            ended: Ending::parse(str_of(m, "ended")?).ok_or("unknown ending")?,
            steps: u64_of(m, "steps")? as usize,
            error: match field(m, "error")? {
                Value::Null => None,
                Value::String(s) => Some(s.clone()),
                _ => return Err("error is neither null nor text".into()),
            },
        },
        "note" => Entry::Note { message: str_of(m, "message")?.into() },
        t => return Err(format!("unknown entry type {t:?}")),
    })
}
