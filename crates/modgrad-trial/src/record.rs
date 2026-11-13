//! Record types (schema 1), strict parsing and validation.
//!
//! Three JSON documents, each at most 64 KiB: a task, an attempt and a
//! check. Unknown fields are rejected. `validate()` checks everything that
//! can be checked from one record alone; `validate_against` checks the
//! cross-record invariants (counts, ids).

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;

/// Schema version understood by this crate.
pub const SCHEMA: u64 = 1;
/// Maximum size of a record document in bytes.
pub const MAX_RECORD_BYTES: usize = 64 * 1024;
const MAX_TITLE: usize = 120;
const MAX_TEXT: usize = 4000;

/// Why a record was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// Input larger than [`MAX_RECORD_BYTES`].
    TooLarge(usize),
    /// Not valid JSON, or shape/unknown-field mismatch.
    Json(String),
    /// `trial_schema` missing or not 1.
    Schema(String),
    /// `kind` missing or not the expected one.
    Kind { expected: Kind, found: String },
    /// A field failed validation.
    Invalid { field: String, reason: String },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecordError::TooLarge(n) => write!(f, "record is {n} bytes, limit is {MAX_RECORD_BYTES}"),
            RecordError::Json(e) => write!(f, "bad json: {e}"),
            RecordError::Schema(s) => write!(f, "unsupported trial_schema: {s}"),
            RecordError::Kind { expected, found } => {
                write!(f, "wrong kind: expected {expected}, found {found}")
            }
            RecordError::Invalid { field, reason } => write!(f, "invalid {field}: {reason}"),
        }
    }
}
impl std::error::Error for RecordError {}

fn bad(field: &str, reason: impl Into<String>) -> RecordError {
    RecordError::Invalid { field: field.to_string(), reason: reason.into() }
}

/// Which record a document is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Task,
    Attempt,
    Check,
}
impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Task => "task",
            Kind::Attempt => "attempt",
            Kind::Check => "check",
        })
    }
}

/// Outcome of a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Holds,
    Fails,
    Invalid,
    NotReproduced,
}
impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Verdict::Holds => "holds",
            Verdict::Fails => "fails",
            Verdict::Invalid => "invalid",
            Verdict::NotReproduced => "not_reproduced",
        })
    }
}

/// Standing of an attempt, computed from its checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Open,
    Accepted,
    Rejected,
    Disputed,
}
impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Status::Open => "open",
            Status::Accepted => "accepted",
            Status::Rejected => "rejected",
            Status::Disputed => "disputed",
        })
    }
}

/// What is measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub name: String,
    pub unit: String,
    pub higher_better: bool,
}

/// A file whose content hash must not change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sealed {
    pub path: String,
    pub sha256: String,
}

/// Where the task's code lives and which files may change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub repo: String,
    pub commit: String,
    pub path: String,
    pub surface: Vec<String>,
    pub sealed: Vec<Sealed>,
}

/// Resource limits for one evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub wall_seconds: u64,
    pub max_params: u64,
}

/// Statistical protocol: public dev seeds, number of secret hidden seeds
/// and the thresholds of the decision rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub dev_seeds: Vec<u64>,
    pub hidden_seeds: u32,
    pub min_effect: f64,
    pub se_multiple: f64,
}

/// Reference result of the unmodified task on the dev seeds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Baseline {
    pub dev_scores: Vec<f64>,
    pub rows_digest: String,
}

/// A task definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub trial_schema: u64,
    pub kind: Kind,
    pub slug: String,
    pub title: String,
    pub summary: String,
    pub metric: Metric,
    pub package: Package,
    pub budget: Budget,
    pub protocol: Protocol,
    pub baseline: Baseline,
    pub verifiers: Vec<String>,
    pub created_unix: u64,
}

/// Where an attempt's patched code can be fetched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub repo: String,
    pub commit: String,
}

/// The author's own dev-seed evaluation of the patch and of its parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DevScores {
    pub scores: Vec<f64>,
    pub parent_scores: Vec<f64>,
    pub rows_digest: String,
}

/// A claim that a patch improves a task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attempt {
    pub trial_schema: u64,
    pub kind: Kind,
    /// Task id, `<project>/<slug>`.
    pub task: String,
    /// `"baseline"` or the run id of the accepted attempt built upon.
    pub parent: String,
    pub title: String,
    pub rationale: String,
    pub predicted_gain: f64,
    pub source: Source,
    pub patch_sha256: String,
    pub dev: DevScores,
    pub created_unix: u64,
}

/// A verifier's scores on the hidden seeds, paired with the parent's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HiddenScores {
    pub scores: Vec<f64>,
    pub parent_scores: Vec<f64>,
}

/// An independent re-run of an attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub trial_schema: u64,
    pub kind: Kind,
    pub task: String,
    /// Run id of the attempt checked, `<project>/attempt.<slug>.<n>`.
    pub attempt: String,
    pub surface_ok: bool,
    pub sealed_ok: bool,
    pub budget_ok: bool,
    pub dev_digest_match: bool,
    /// Absent when the check stopped before scoring (e.g. an invalid patch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden: Option<HiddenScores>,
    pub verdict: Verdict,
    pub notes: String,
    pub created_unix: u64,
}

// ---------- run names ----------

/// Run name of a task record: `task.<slug>`.
pub fn task_run_name(slug: &str) -> String {
    format!("task.{slug}")
}

fn numbered(name: &str, prefix: &str, slug: &str) -> bool {
    let Some(rest) = name.strip_prefix(prefix).and_then(|r| r.strip_prefix(slug)) else {
        return false;
    };
    let Some(n) = rest.strip_prefix('.') else { return false };
    !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
        && (n == "0" || !n.starts_with('0'))
}

/// True for `attempt.<slug>.<n>` with `n` decimal, no leading zeros.
pub fn is_attempt_run_name(name: &str, slug: &str) -> bool {
    numbered(name, "attempt.", slug)
}

/// True for `check.<slug>.<n>` with `n` decimal, no leading zeros.
pub fn is_check_run_name(name: &str, slug: &str) -> bool {
    numbered(name, "check.", slug)
}

// ---------- validation helpers ----------

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn check_slug(field: &str, s: &str) -> Result<(), RecordError> {
    if (1..=40).contains(&s.len())
        && s.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-'))
    {
        Ok(())
    } else {
        Err(bad(field, "must match [a-z0-9-]{1,40}"))
    }
}

fn check_commit(field: &str, s: &str) -> Result<(), RecordError> {
    if is_hex(s, 40) { Ok(()) } else { Err(bad(field, "must be 40 lower-case hex characters")) }
}

fn check_sha(field: &str, s: &str) -> Result<(), RecordError> {
    if is_hex(s, 64) { Ok(()) } else { Err(bad(field, "must be 64 lower-case hex characters")) }
}

fn check_rows_digest(field: &str, s: &str) -> Result<(), RecordError> {
    match s.strip_prefix("sha256:") {
        Some(h) if is_hex(h, 64) => Ok(()),
        _ => Err(bad(field, "must be \"sha256:\" followed by 64 lower-case hex characters")),
    }
}

fn check_finite(field: &str, v: f64) -> Result<(), RecordError> {
    if v.is_finite() { Ok(()) } else { Err(bad(field, "must be finite")) }
}

fn check_scores(field: &str, v: &[f64]) -> Result<(), RecordError> {
    match v.iter().find(|x| !x.is_finite()) {
        Some(_) => Err(bad(field, "scores must be finite")),
        None => Ok(()),
    }
}

fn check_pair(field: &str, scores: &[f64], parent: &[f64]) -> Result<(), RecordError> {
    check_scores(&format!("{field}.scores"), scores)?;
    check_scores(&format!("{field}.parent_scores"), parent)?;
    if scores.len() != parent.len() {
        return Err(bad(field, "scores and parent_scores differ in length"));
    }
    if scores.len() < 2 {
        return Err(bad(field, "need at least 2 scores"));
    }
    Ok(())
}

fn check_text(field: &str, s: &str, cap: usize) -> Result<(), RecordError> {
    if s.chars().count() > cap {
        Err(bad(field, format!("longer than {cap} characters")))
    } else {
        Ok(())
    }
}

fn check_title(field: &str, s: &str) -> Result<(), RecordError> {
    if s.trim().is_empty() {
        return Err(bad(field, "must not be empty"));
    }
    check_text(field, s, MAX_TITLE)
}

fn check_nonempty(field: &str, s: &str) -> Result<(), RecordError> {
    if s.trim().is_empty() { Err(bad(field, "must not be empty")) } else { Ok(()) }
}

/// Relative path without `..`, `.`, empty segments, leading `/` or backslash.
fn check_rel_path(field: &str, p: &str, allow_empty: bool) -> Result<(), RecordError> {
    if p.is_empty() {
        return if allow_empty { Ok(()) } else { Err(bad(field, "must not be empty")) };
    }
    if p.starts_with('/') || p.contains('\\') {
        return Err(bad(field, "must be relative, without backslashes"));
    }
    let body = p.strip_suffix('/').unwrap_or(p);
    if body.is_empty() || body.split('/').any(|s| s.is_empty() || s == ".." || s == ".") {
        return Err(bad(field, "must not contain empty, . or .. segments"));
    }
    Ok(())
}

/// Split `<project>/<name>` into its two non-empty halves.
fn split_id<'a>(field: &str, id: &'a str) -> Result<(&'a str, &'a str), RecordError> {
    match id.split_once('/') {
        Some((p, n))
            if !p.is_empty()
                && !n.is_empty()
                && !n.contains('/')
                && !id.chars().any(|c| c.is_whitespace() || c.is_control()) =>
        {
            Ok((p, n))
        }
        _ => Err(bad(field, "must be <project>/<name> with a non-empty project")),
    }
}

/// Slug of a task id `<project>/<slug>`.
fn task_id_slug<'a>(field: &str, id: &'a str) -> Result<&'a str, RecordError> {
    let (_, slug) = split_id(field, id)?;
    check_slug(field, slug)?;
    Ok(slug)
}

fn check_header(schema: u64, kind: Kind, expected: Kind) -> Result<(), RecordError> {
    if schema != SCHEMA {
        return Err(RecordError::Schema(schema.to_string()));
    }
    if kind != expected {
        return Err(RecordError::Kind { expected, found: kind.to_string() });
    }
    Ok(())
}

// ---------- validate ----------

impl Task {
    /// Single-record checks; see the module docs.
    pub fn validate(&self) -> Result<(), RecordError> {
        check_header(self.trial_schema, self.kind, Kind::Task)?;
        check_slug("slug", &self.slug)?;
        check_title("title", &self.title)?;
        check_text("summary", &self.summary, MAX_TEXT)?;
        check_nonempty("metric.name", &self.metric.name)?;
        let p = &self.package;
        check_nonempty("package.repo", &p.repo)?;
        check_commit("package.commit", &p.commit)?;
        check_rel_path("package.path", &p.path, true)?;
        if p.surface.is_empty() {
            return Err(bad("package.surface", "must not be empty"));
        }
        for s in &p.surface {
            check_rel_path("package.surface", s, false)?;
        }
        for s in &p.sealed {
            check_rel_path("package.sealed.path", &s.path, false)?;
            check_sha("package.sealed.sha256", &s.sha256)?;
        }
        let pr = &self.protocol;
        if pr.dev_seeds.is_empty() {
            return Err(bad("protocol.dev_seeds", "must not be empty"));
        }
        let uniq: HashSet<_> = pr.dev_seeds.iter().collect();
        if uniq.len() != pr.dev_seeds.len() {
            return Err(bad("protocol.dev_seeds", "must not contain duplicates"));
        }
        if pr.hidden_seeds < 2 {
            return Err(bad("protocol.hidden_seeds", "must be at least 2"));
        }
        check_finite("protocol.min_effect", pr.min_effect)?;
        if pr.min_effect < 0.0 {
            return Err(bad("protocol.min_effect", "must be >= 0"));
        }
        check_finite("protocol.se_multiple", pr.se_multiple)?;
        if pr.se_multiple < 0.0 {
            return Err(bad("protocol.se_multiple", "must be >= 0"));
        }
        check_scores("baseline.dev_scores", &self.baseline.dev_scores)?;
        if self.baseline.dev_scores.len() != pr.dev_seeds.len() {
            return Err(bad("baseline.dev_scores", "must have one score per dev seed"));
        }
        check_rows_digest("baseline.rows_digest", &self.baseline.rows_digest)?;
        for v in &self.verifiers {
            check_nonempty("verifiers", v)?;
        }
        Ok(())
    }
}

impl Attempt {
    /// Single-record checks; see the module docs.
    pub fn validate(&self) -> Result<(), RecordError> {
        check_header(self.trial_schema, self.kind, Kind::Attempt)?;
        let slug = task_id_slug("task", &self.task)?;
        if self.parent != "baseline" {
            let (_, name) = split_id("parent", &self.parent)?;
            if !is_attempt_run_name(name, slug) {
                return Err(bad("parent", "must be \"baseline\" or an attempt run id of this task"));
            }
        }
        check_title("title", &self.title)?;
        check_text("rationale", &self.rationale, MAX_TEXT)?;
        check_finite("predicted_gain", self.predicted_gain)?;
        check_nonempty("source.repo", &self.source.repo)?;
        check_commit("source.commit", &self.source.commit)?;
        check_sha("patch_sha256", &self.patch_sha256)?;
        check_pair("dev", &self.dev.scores, &self.dev.parent_scores)?;
        check_rows_digest("dev.rows_digest", &self.dev.rows_digest)?;
        Ok(())
    }

    /// Cross-record checks against the task it targets: the task id names
    /// this task's slug and the dev score count equals the dev seed count.
    pub fn validate_against(&self, task: &Task) -> Result<(), RecordError> {
        self.validate()?;
        task.validate()?;
        if task_id_slug("task", &self.task)? != task.slug {
            return Err(bad("task", "does not name this task"));
        }
        let n = task.protocol.dev_seeds.len();
        if self.dev.scores.len() != n {
            return Err(bad("dev.scores", "must have one score per dev seed"));
        }
        Ok(())
    }
}

impl Check {
    /// Single-record checks; see the module docs.
    pub fn validate(&self) -> Result<(), RecordError> {
        check_header(self.trial_schema, self.kind, Kind::Check)?;
        let slug = task_id_slug("task", &self.task)?;
        let (_, name) = split_id("attempt", &self.attempt)?;
        if !is_attempt_run_name(name, slug) {
            return Err(bad("attempt", "must be an attempt run id of this task"));
        }
        if let Some(h) = &self.hidden {
            check_pair("hidden", &h.scores, &h.parent_scores)?;
        }
        check_text("notes", &self.notes, MAX_TEXT)?;
        Ok(())
    }

    /// Cross-record checks against the task and the attempt checked: ids
    /// agree, and the hidden score count equals `hidden_seeds`.
    pub fn validate_against(&self, task: &Task, attempt: &Attempt) -> Result<(), RecordError> {
        self.validate()?;
        task.validate()?;
        attempt.validate_against(task)?;
        if self.task != attempt.task {
            return Err(bad("task", "differs from the attempt's task"));
        }
        if task_id_slug("task", &self.task)? != task.slug {
            return Err(bad("task", "does not name this task"));
        }
        if let Some(h) = &self.hidden {
            if h.scores.len() != task.protocol.hidden_seeds as usize {
                return Err(bad("hidden.scores", "must have one score per hidden seed"));
            }
        }
        Ok(())
    }
}

// ---------- parsing ----------

fn parse_checked<T: for<'de> Deserialize<'de>>(
    input: &str,
    expected: Kind,
) -> Result<T, RecordError> {
    if input.len() > MAX_RECORD_BYTES {
        return Err(RecordError::TooLarge(input.len()));
    }
    let v: serde_json::Value =
        serde_json::from_str(input).map_err(|e| RecordError::Json(e.to_string()))?;
    match v.get("trial_schema").and_then(|s| s.as_u64()) {
        Some(SCHEMA) => {}
        Some(n) => return Err(RecordError::Schema(n.to_string())),
        None => return Err(RecordError::Schema("missing".into())),
    }
    match v.get("kind").and_then(|k| k.as_str()) {
        Some(k) if k == expected.to_string() => {}
        Some(k) => return Err(RecordError::Kind { expected, found: k.to_string() }),
        None => return Err(RecordError::Kind { expected, found: "missing".into() }),
    }
    serde_json::from_value(v).map_err(|e| RecordError::Json(e.to_string()))
}

/// Parse and validate a task document.
pub fn parse_task(input: &str) -> Result<Task, RecordError> {
    let t: Task = parse_checked(input, Kind::Task)?;
    t.validate()?;
    Ok(t)
}

/// Parse and validate an attempt document.
pub fn parse_attempt(input: &str) -> Result<Attempt, RecordError> {
    let a: Attempt = parse_checked(input, Kind::Attempt)?;
    a.validate()?;
    Ok(a)
}

/// Parse and validate a check document.
pub fn parse_check(input: &str) -> Result<Check, RecordError> {
    let c: Check = parse_checked(input, Kind::Check)?;
    c.validate()?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h40() -> String { "ab".repeat(20) }
    fn h64() -> String { "cd".repeat(32) }

    fn task_json() -> String {
        format!(r#"{{
  "trial_schema": 1, "kind": "task",
  "slug": "example", "title": "Example", "summary": "A summary",
  "metric": {{ "name": "score", "unit": "%", "higher_better": true }},
  "package": {{
    "repo": "https://example.org/r", "commit": "{c}", "path": "trials/example",
    "surface": ["program/src/lib.rs"],
    "sealed": [ {{ "path": "harness/src/lib.rs", "sha256": "{s}" }} ]
  }},
  "budget": {{ "wall_seconds": 120, "max_params": 2000000 }},
  "protocol": {{ "dev_seeds": [1, 2, 3, 4, 5], "hidden_seeds": 5, "min_effect": 1.0, "se_multiple": 2.0 }},
  "baseline": {{ "dev_scores": [83.1, 84.0, 83.5, 84.2, 83.9], "rows_digest": "sha256:{s}" }},
  "verifiers": ["alice"],
  "created_unix": 0
}}"#, c = h40(), s = h64())
    }

    fn attempt_json() -> String {
        format!(r#"{{
  "trial_schema": 1, "kind": "attempt",
  "task": "proj/example", "parent": "baseline",
  "title": "Better", "rationale": "because", "predicted_gain": 2.0,
  "source": {{ "repo": "https://example.org/r", "commit": "{c}" }},
  "patch_sha256": "{s}",
  "dev": {{ "scores": [85.0, 86.1, 85.4, 86.0, 85.9], "parent_scores": [83.1, 84.0, 83.5, 84.2, 83.9], "rows_digest": "sha256:{s}" }},
  "created_unix": 0
}}"#, c = h40(), s = h64())
    }

    fn check_json() -> String {
        r#"{
  "trial_schema": 1, "kind": "check",
  "task": "proj/example", "attempt": "player/attempt.example.1",
  "surface_ok": true, "sealed_ok": true, "budget_ok": true, "dev_digest_match": true,
  "hidden": { "scores": [85.2, 85.9, 85.1, 86.3, 85.6], "parent_scores": [83.4, 83.8, 83.3, 84.5, 83.7] },
  "verdict": "holds", "notes": "", "created_unix": 0
}"#.to_string()
    }

    fn norm(s: &str) -> serde_json::Value { serde_json::from_str(s).unwrap() }

    #[test]
    fn examples_round_trip() {
        let t = parse_task(&task_json()).unwrap();
        assert_eq!(serde_json::to_value(&t).unwrap(), norm(&task_json()));
        let a = parse_attempt(&attempt_json()).unwrap();
        assert_eq!(serde_json::to_value(&a).unwrap(), norm(&attempt_json()));
        let c = parse_check(&check_json()).unwrap();
        assert_eq!(serde_json::to_value(&c).unwrap(), norm(&check_json()));
        assert_eq!(c.verdict, Verdict::Holds);
        a.validate_against(&t).unwrap();
        c.validate_against(&t, &a).unwrap();
    }

    fn task() -> Task { parse_task(&task_json()).unwrap() }
    fn attempt() -> Attempt { parse_attempt(&attempt_json()).unwrap() }
    fn check() -> Check { parse_check(&check_json()).unwrap() }

    fn rejects_task(f: impl FnOnce(&mut Task)) {
        let mut t = task();
        f(&mut t);
        assert!(matches!(t.validate(), Err(RecordError::Invalid { .. })), "{:?}", t.validate());
    }
    fn rejects_attempt(f: impl FnOnce(&mut Attempt)) {
        let mut a = attempt();
        f(&mut a);
        assert!(matches!(a.validate(), Err(RecordError::Invalid { .. })), "{:?}", a.validate());
    }
    fn rejects_check(f: impl FnOnce(&mut Check)) {
        let mut c = check();
        f(&mut c);
        assert!(matches!(c.validate(), Err(RecordError::Invalid { .. })), "{:?}", c.validate());
    }

    #[test]
    fn slug_rule() {
        for ok in ["a", "a-1", &"a".repeat(40)] {
            let mut t = task();
            t.slug = ok.into();
            assert!(t.validate().is_ok(), "{ok}");
        }
        for b in ["", "A", "a_b", "a b", &"a".repeat(41), "a/b"] {
            rejects_task(|t| t.slug = b.into());
        }
    }

    #[test]
    fn hex_rules() {
        rejects_task(|t| t.package.commit = "AB".repeat(20));
        rejects_task(|t| t.package.commit = "ab".repeat(19));
        rejects_task(|t| t.package.sealed[0].sha256 = "g".repeat(64));
        rejects_task(|t| t.package.sealed[0].sha256 = "cd".repeat(31));
        rejects_task(|t| t.baseline.rows_digest = h64());
        rejects_task(|t| t.baseline.rows_digest = format!("sha256:{}", "CD".repeat(32)));
        rejects_attempt(|a| a.source.commit = "x".repeat(40));
        rejects_attempt(|a| a.patch_sha256 = "cd".repeat(33));
        rejects_attempt(|a| a.dev.rows_digest = "sha256:abc".into());
    }

    #[test]
    fn seeds_rules() {
        rejects_task(|t| { t.protocol.dev_seeds = vec![]; t.baseline.dev_scores = vec![]; });
        rejects_task(|t| t.protocol.dev_seeds = vec![1, 1, 2, 3, 4]);
        rejects_task(|t| t.protocol.hidden_seeds = 1);
        let mut t = task();
        t.protocol.hidden_seeds = 2;
        assert!(t.validate().is_ok());
    }

    #[test]
    fn thresholds_rules() {
        rejects_task(|t| t.protocol.min_effect = -0.1);
        rejects_task(|t| t.protocol.min_effect = f64::NAN);
        rejects_task(|t| t.protocol.se_multiple = -1.0);
        rejects_task(|t| t.protocol.se_multiple = f64::INFINITY);
        let mut t = task();
        t.protocol.min_effect = 0.0;
        t.protocol.se_multiple = 0.0;
        assert!(t.validate().is_ok());
    }

    #[test]
    fn score_rules() {
        rejects_task(|t| t.baseline.dev_scores[0] = f64::NAN);
        rejects_task(|t| { t.baseline.dev_scores.pop(); });
        rejects_attempt(|a| a.dev.scores[1] = f64::INFINITY);
        rejects_attempt(|a| { a.dev.scores.pop(); });
        rejects_attempt(|a| { a.dev.scores.truncate(1); a.dev.parent_scores.truncate(1); });
        rejects_attempt(|a| a.predicted_gain = f64::NAN);
        rejects_check(|c| c.hidden.as_mut().unwrap().scores[0] = f64::NAN);
        rejects_check(|c| { c.hidden.as_mut().unwrap().parent_scores.pop(); });
        rejects_check(|c| {
            let h = c.hidden.as_mut().unwrap();
            h.scores.truncate(1);
            h.parent_scores.truncate(1);
        });
        let mut c = check();
        c.hidden = None;
        assert!(c.validate().is_ok());
    }

    #[test]
    fn surface_and_path_rules() {
        rejects_task(|t| t.package.surface = vec![]);
        rejects_task(|t| t.package.surface = vec!["/abs.rs".into()]);
        rejects_task(|t| t.package.surface = vec!["a/../b.rs".into()]);
        rejects_task(|t| t.package.surface = vec!["a\\b.rs".into()]);
        rejects_task(|t| t.package.surface = vec!["".into()]);
        rejects_task(|t| t.package.sealed[0].path = "../x".into());
        rejects_task(|t| t.package.path = "/x".into());
        let mut t = task();
        t.package.path = String::new();
        assert!(t.validate().is_ok());
        t.package.path = "trials/example/".into();
        assert!(t.validate().is_ok());
    }

    #[test]
    fn length_caps() {
        rejects_task(|t| t.title = "x".repeat(121));
        rejects_task(|t| t.title = String::new());
        rejects_task(|t| t.summary = "x".repeat(4001));
        rejects_attempt(|a| a.title = "x".repeat(121));
        rejects_attempt(|a| a.rationale = "x".repeat(4001));
        rejects_check(|c| c.notes = "x".repeat(4001));
        let mut a = attempt();
        a.title = "é".repeat(120);
        a.rationale = "é".repeat(4000);
        assert!(a.validate().is_ok()); // counted in chars, not bytes
    }

    #[test]
    fn id_rules() {
        rejects_attempt(|a| a.task = "example".into());
        rejects_attempt(|a| a.task = "/example".into());
        rejects_attempt(|a| a.task = "proj/Bad_Slug".into());
        rejects_attempt(|a| a.parent = "".into());
        rejects_attempt(|a| a.parent = "p/attempt.other.1".into());
        rejects_attempt(|a| a.parent = "p/attempt.example.01".into());
        let mut a = attempt();
        a.parent = "p/attempt.example.7".into();
        assert!(a.validate().is_ok());
        rejects_check(|c| c.attempt = "attempt.example.1".into());
        rejects_check(|c| c.attempt = "p/check.example.1".into());
        rejects_check(|c| c.task = "nope".into());
    }

    #[test]
    fn verifiers_rule() {
        rejects_task(|t| t.verifiers = vec!["".into()]);
        rejects_task(|t| t.verifiers = vec!["ok".into(), "  ".into()]);
        let mut t = task();
        t.verifiers = vec!["a".into(), "b".into()];
        assert!(t.validate().is_ok());
    }

    #[test]
    fn metric_and_package_nonempty() {
        rejects_task(|t| t.metric.name = String::new());
        rejects_task(|t| t.package.repo = String::new());
    }

    #[test]
    fn parse_rejects_envelope_problems() {
        let big = format!("{}{}", task_json(), " ".repeat(65 * 1024));
        assert!(matches!(parse_task(&big), Err(RecordError::TooLarge(_))));
        let w = task_json().replace("\"trial_schema\": 1", "\"trial_schema\": 2");
        assert!(matches!(parse_task(&w), Err(RecordError::Schema(_))));
        let w = task_json().replace("\"trial_schema\": 1,", "");
        assert!(matches!(parse_task(&w), Err(RecordError::Schema(_))));
        assert!(matches!(parse_task(&attempt_json()), Err(RecordError::Kind { .. })));
        assert!(matches!(parse_attempt(&check_json()), Err(RecordError::Kind { .. })));
        assert!(matches!(parse_check(&task_json()), Err(RecordError::Kind { .. })));
        let w = task_json().replace("\"slug\": \"example\",", "\"slug\": \"example\", \"extra\": 1,");
        assert!(matches!(parse_task(&w), Err(RecordError::Json(_))));
        let w = task_json().replace("\"unit\": \"%\"", "\"unit\": \"%\", \"x\": 1");
        assert!(matches!(parse_task(&w), Err(RecordError::Json(_)))); // nested too
        assert!(matches!(parse_task("{"), Err(RecordError::Json(_))));
        let w = task_json().replace("\"slug\": \"example\"", "\"slug\": \"BAD\"");
        assert!(matches!(parse_task(&w), Err(RecordError::Invalid { .. })));
        let w = check_json().replace("\"holds\"", "\"maybe\"");
        assert!(matches!(parse_check(&w), Err(RecordError::Json(_))));
    }

    #[test]
    fn verdict_and_status_strings() {
        for (v, s) in [
            (Verdict::Holds, "holds"),
            (Verdict::Fails, "fails"),
            (Verdict::Invalid, "invalid"),
            (Verdict::NotReproduced, "not_reproduced"),
        ] {
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{s}\""));
            assert_eq!(v.to_string(), s);
        }
        for (v, s) in [
            (Status::Open, "open"),
            (Status::Accepted, "accepted"),
            (Status::Rejected, "rejected"),
            (Status::Disputed, "disputed"),
        ] {
            assert_eq!(serde_json::to_string(&v).unwrap(), format!("\"{s}\""));
        }
    }

    #[test]
    fn cross_record_checks() {
        let t = task();
        let a = attempt();
        let c = check();
        let mut a2 = a.clone();
        a2.task = "proj/other".into();
        assert!(a2.validate_against(&t).is_err());
        let mut a2 = a.clone();
        a2.dev.scores.push(1.0);
        a2.dev.parent_scores.push(1.0);
        assert!(a2.validate_against(&t).is_err());
        let mut c2 = c.clone();
        c2.hidden.as_mut().unwrap().scores.push(1.0);
        c2.hidden.as_mut().unwrap().parent_scores.push(1.0);
        assert!(c2.validate_against(&t, &a).is_err());
        let mut c2 = c.clone();
        c2.task = "proj/other".into();
        c2.attempt = "player/attempt.other.1".into();
        assert!(c2.validate_against(&t, &a).is_err());
        let mut c2 = c.clone();
        c2.attempt = "player/attempt.example.1".into();
        assert!(c2.validate_against(&t, &a).is_ok());
    }

    #[test]
    fn run_names() {
        assert_eq!(task_run_name("ex"), "task.ex");
        assert!(is_attempt_run_name("attempt.ex.0", "ex"));
        assert!(is_attempt_run_name("attempt.ex.12", "ex"));
        for b in ["attempt.ex.", "attempt.ex.01", "attempt.ex.1a", "attempt.ex2.1", "attempt.e.1", "check.ex.1", "attempt.ex", "attempt.ex.-1"] {
            assert!(!is_attempt_run_name(b, "ex"), "{b}");
        }
        assert!(is_check_run_name("check.ex.3", "ex"));
        assert!(!is_check_run_name("check.ex.03", "ex"));
        assert!(!is_check_run_name("attempt.ex.3", "ex"));
    }
}
