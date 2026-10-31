//! `chess_qa`: one verified question about a position, from the curriculum of
//! `modgrad_chess::curriculum`, as a one-step episode.
//!
//! A case holds the fields of a [`QaItem`] that re-derive it. The question is
//! typed by the item's answer type:
//!
//! | answer type | questions (ids) |
//! |---|---|
//! | `bool` | Bool (`answer`) |
//! | `piece_or_empty` | Choice over [`PIECE_SPACE`] (`answer`) |
//! | `int` | Score, levels `0..=10`, counts above 10 clamp (`answer`) |
//! | `square_list` | Subset over [`SQUARE_SPACE`], all 64 squares (`answer`) |
//! | `uci_move_list` | Subset over `chess_move`, the legal moves of the queried position (`answer`) |
//! | `piece_square_list` | one Choice over [`PIECE_SPACE`] per square of the line (`sq_e1`, ...) |
//! | `material_by_color` | two Scores, levels `0..MATERIAL_LEVELS` (`white`, `black`) |
//! | `attackers_defenders` | Choice over pieces for the occupant (`occupant`), Subsets over squares (`attackers`, `defenders`) |
//!
//! All 13 curriculum task types are supported. For `attackers_defenders` the
//! piece on each chosen square is read from the position, not asked.
//!
//! Invariants:
//!
//! * The answer is rebuilt from the Answers into the curriculum's canonical
//!   JSON, and the outcome is `grade(item, predicted)` as 1.0 or 0.0; an
//!   episode that was never answered scores 0.
//! * A Subset member is a square or move with p > 0.5; a Bool is true at p > 0.5.
//! * Square classes are shakmaty's: a1 = 0, b1 = 1, ..., h8 = 63. Piece
//!   classes: 0 empty, 1..=6 white P N B R Q K, 7..=12 black p n b r q k.

use super::chess_game::legal_options;
use crate::episode::{
    Answer, Answers, Decider, Domain, Ending, EpisodeError, Opt, Outcome, Question, Questions, Space,
    TokenDomain, TokenSpec, TokenView,
};
use crate::{hash_seq, split_of, Split};
use modgrad_chess::curriculum::{
    answer as oracle_answer, diagonals, generate, grade, self_play_games, PositionPool, QaItem, Stage,
};
use modgrad_chess::elo::PolicyFactory;
use modgrad_chess::encode::{encode, parse_fen};
use modgrad_chess::policy::{GreedyMaterial, Policy, RandomPolicy};
use modgrad_chess::shakmaty::{Chess, Color, Piece, Position, Role, Square};
use modgrad_chess::parse_uci;
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;

pub const PIECE_SPACE: Space = Space { name: "chess_piece", n: 13 };
pub const SQUARE_SPACE: Space = Space { name: "chess_square", n: 64 };
pub const MOVE_SPACE: Space = super::chess_game::MOVE_SPACE;
/// `piece_count` levels: 0..=10.
pub const COUNT_LEVELS: u32 = 11;
/// Material levels: 0..=99 points per side.
pub const MATERIAL_LEVELS: u32 = 100;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChessQaCase {
    pub stage: Stage,
    pub task: String,
    pub answer_type: String,
    /// Presented position.
    pub fen: String,
    /// UCI moves applied to `fen` before the question (future stages).
    pub moves: Vec<String>,
    pub query: Value,
    /// The question as text.
    pub question: String,
    /// The canonical answer.
    pub answer: Value,
}

impl ChessQaCase {
    pub fn from_item(it: &QaItem) -> Self {
        Self {
            stage: it.stage,
            task: it.task.clone(),
            answer_type: it.answer_type.clone(),
            fen: it.fen.clone(),
            moves: it.moves.clone(),
            query: it.query.clone(),
            question: it.question.clone(),
            answer: it.answer.clone(),
        }
    }
    /// The item, for the curriculum's `verify` and `grade` (fields the case
    /// does not keep are empty).
    pub fn item(&self) -> QaItem {
        QaItem {
            id: 0,
            stage: self.stage,
            task: self.task.clone(),
            fen: self.fen.clone(),
            moves: self.moves.clone(),
            moves_san: Vec::new(),
            question: self.question.clone(),
            query: self.query.clone(),
            answer: self.answer.clone(),
            answer_type: self.answer_type.clone(),
        }
    }
    /// The queried position: `fen` after `moves`.
    pub fn position(&self) -> Result<Chess, String> {
        let mut pos = parse_fen(&self.fen)?;
        for u in &self.moves {
            let m = parse_uci(&pos, u).ok_or_else(|| format!("illegal move {u}"))?;
            pos.play_unchecked(m);
        }
        Ok(pos)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChessQaState {
    /// The answer rebuilt from the Answers; `None` until answered.
    pub predicted: Option<Value>,
}

/// What a decider reads: `tokens` (69, POV-encoded, the queried position) is
/// what the brain reads; the rest is for text and teacher deciders.
#[derive(Clone, Debug, PartialEq)]
pub struct QaView {
    pub tokens: Vec<u32>,
    /// The queried position.
    pub fen: String,
    pub task: String,
    pub query: Value,
}

impl TokenView for QaView {
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

/// Items from the curriculum, drawn by seed. The bank is generated once, from
/// self-play of a random and a greedy policy.
pub struct ChessQa {
    bank: Vec<QaItem>,
}

impl ChessQa {
    /// A bank of `bank_size` items from `seed`: 20 random and 20 greedy
    /// self-play games (200 plies at most) feed `generate`.
    pub fn new(bank_size: usize, seed: u64) -> Self {
        let rnd: PolicyFactory = Arc::new(|s| Box::new(RandomPolicy::new(s)) as Box<dyn Policy>);
        let grd: PolicyFactory = Arc::new(|s| Box::new(GreedyMaterial::new(s)) as Box<dyn Policy>);
        let mut games = self_play_games(20, &rnd, 200, seed);
        games.extend(self_play_games(20, &grd, 200, seed.wrapping_add(1)));
        let pool = PositionPool::new(games);
        Self { bank: generate(&pool, bank_size, seed) }
    }
    pub fn bank(&self) -> &[QaItem] {
        &self.bank
    }
}

fn piece_class(p: Option<Piece>) -> u32 {
    match p {
        None => 0,
        Some(p) => p.role as u32 + if p.color == Color::White { 0 } else { 6 },
    }
}

fn piece_text(p: Option<Piece>) -> String {
    match p {
        None => "empty".into(),
        Some(p) => format!("{} {:?}", if p.color == Color::White { "white" } else { "black" }, p.role).to_lowercase(),
    }
}

fn piece_options() -> Vec<Opt> {
    const CHARS: &str = "PNBRQKpnbrqk";
    let mut v = vec![Opt { key: "empty".into(), text: "empty".into(), class: 0 }];
    for c in CHARS.chars() {
        let role = Role::from_char(c).expect("a role char");
        let color = Color::from_white(c.is_ascii_uppercase());
        let p = Piece { color, role };
        v.push(Opt { key: c.to_string(), text: piece_text(Some(p)), class: piece_class(Some(p)) });
    }
    v
}

fn square_options() -> Vec<Opt> {
    (0..64u32)
        .map(|i| {
            let name = Square::new(i).to_string();
            Opt { key: name.clone(), text: name, class: i }
        })
        .collect()
}

/// The squares of the line a `piece_on_*` query names, in the curriculum's order.
fn line_squares(task: &str, query: &Value) -> Result<Vec<Square>, String> {
    let ch = |k: &str| query[k].as_str().and_then(|s| s.chars().next()).ok_or_else(|| format!("missing {k}"));
    match task {
        "piece_on_file" => {
            let f = (ch("file")? as u8).wrapping_sub(b'a') as u32;
            (f < 8).then(|| (0..8).map(|r| Square::new(r * 8 + f)).collect()).ok_or_else(|| "bad file".into())
        }
        "piece_on_rank" => {
            let r = (ch("rank")? as u8).wrapping_sub(b'1') as u32;
            (r < 8).then(|| (0..8).map(|f| Square::new(r * 8 + f)).collect()).ok_or_else(|| "bad rank".into())
        }
        "piece_on_diagonal" => {
            let id = query["diagonal"].as_str().ok_or("missing diagonal")?;
            diagonals()
                .into_iter()
                .find(|l| format!("{}-{}", l[0], l[l.len() - 1]) == id)
                .ok_or_else(|| "unknown diagonal".into())
        }
        _ => Err(format!("{task} has no line")),
    }
}

fn line_question_id(s: Square) -> String {
    format!("sq_{s}")
}

fn questions_of(case: &ChessQaCase, pos: &Chess) -> Result<Questions, String> {
    let q = &case.question;
    let one = |id: &str, question: Question| vec![(id.to_string(), question)];
    Ok(match case.answer_type.as_str() {
        "bool" => one("answer", Question::Bool { prompt: q.clone() }),
        "piece_or_empty" => one(
            "answer",
            Question::Choice { prompt: q.clone(), space: PIECE_SPACE, options: piece_options() },
        ),
        "int" => one("answer", Question::Score { prompt: q.clone(), levels: COUNT_LEVELS }),
        "square_list" => one(
            "answer",
            Question::Subset { prompt: q.clone(), space: SQUARE_SPACE, options: square_options() },
        ),
        "uci_move_list" => {
            let options = legal_options(pos);
            if options.is_empty() {
                return Err("no legal moves to list".into());
            }
            one("answer", Question::Subset { prompt: q.clone(), space: MOVE_SPACE, options })
        }
        "piece_square_list" => line_squares(&case.task, &case.query)?
            .into_iter()
            .map(|s| {
                (
                    line_question_id(s),
                    Question::Choice {
                        prompt: format!("{q} What is on {s}?"),
                        space: PIECE_SPACE,
                        options: piece_options(),
                    },
                )
            })
            .collect(),
        "material_by_color" => ["white", "black"]
            .iter()
            .map(|c| (c.to_string(), Question::Score { prompt: format!("{q} ({c})"), levels: MATERIAL_LEVELS }))
            .collect(),
        "attackers_defenders" => vec![
            (
                "occupant".to_string(),
                Question::Choice {
                    prompt: format!("{q} First: what is on the square?"),
                    space: PIECE_SPACE,
                    options: piece_options(),
                },
            ),
            (
                "attackers".to_string(),
                Question::Subset {
                    prompt: format!("{q} On which squares are the attackers?"),
                    space: SQUARE_SPACE,
                    options: square_options(),
                },
            ),
            (
                "defenders".to_string(),
                Question::Subset {
                    prompt: format!("{q} On which squares are the defenders?"),
                    space: SQUARE_SPACE,
                    options: square_options(),
                },
            ),
        ],
        other => return Err(format!("unsupported answer type {other}")),
    })
}

fn picked<'a>(a: &Answer, options: &'a [Opt]) -> Result<&'a Opt, EpisodeError> {
    match a {
        Answer::Choice { pick, .. } => options.get(*pick).ok_or_else(|| EpisodeError::Domain("pick out of range".into())),
        _ => Err(EpisodeError::Domain("expected a Choice answer".into())),
    }
}

fn members(a: &Answer, options: &[Opt]) -> Result<Vec<String>, EpisodeError> {
    match a {
        Answer::Subset { probs } => {
            Ok(options.iter().zip(probs).filter(|(_, p)| **p > 0.5).map(|(o, _)| o.key.clone()).collect())
        }
        _ => Err(EpisodeError::Domain("expected a Subset answer".into())),
    }
}

fn level(a: &Answer) -> Result<u32, EpisodeError> {
    match a {
        Answer::Score { level, .. } => Ok(*level),
        _ => Err(EpisodeError::Domain("expected a Score answer".into())),
    }
}

/// The canonical JSON of the answers `a` to `qs`.
fn assemble(case: &ChessQaCase, pos: &Chess, qs: &Questions, a: &Answers) -> Result<Value, EpisodeError> {
    let opts = |i: usize| match &qs[i].1 {
        Question::Choice { options, .. } | Question::Subset { options, .. } => Ok(options.as_slice()),
        _ => Err(EpisodeError::Domain("question has no options".into())),
    };
    // A chosen square holding no piece is a wrong answer ("?" never matches), not an error.
    let piece_at = |sq: &str| -> Result<String, EpisodeError> {
        let s: Square = sq.parse().map_err(|_| EpisodeError::Domain(format!("bad square {sq}")))?;
        Ok(format!("{}{sq}", pos.board().piece_at(s).map_or('?', |p| p.char())))
    };
    Ok(match case.answer_type.as_str() {
        "bool" => match &a[0].1 {
            Answer::Bool { p } => json!(*p > 0.5),
            _ => return Err(EpisodeError::Domain("expected a Bool answer".into())),
        },
        "piece_or_empty" => json!(picked(&a[0].1, opts(0)?)?.key),
        "int" => json!(level(&a[0].1)?),
        "square_list" | "uci_move_list" => {
            let mut v = members(&a[0].1, opts(0)?)?;
            v.sort();
            json!(v)
        }
        "piece_square_list" => {
            let squares = line_squares(&case.task, &case.query).map_err(EpisodeError::Domain)?;
            let mut v = Vec::new();
            for (i, s) in squares.iter().enumerate() {
                let key = &picked(&a[i].1, opts(i)?)?.key;
                if key != "empty" {
                    v.push(format!("{key}{s}"));
                }
            }
            json!(v)
        }
        "material_by_color" => json!({ "white": level(&a[0].1)?, "black": level(&a[1].1)? }),
        "attackers_defenders" => {
            let occupant = picked(&a[0].1, opts(0)?)?;
            let list = |i: usize| -> Result<Value, EpisodeError> {
                let mut v = members(&a[i].1, opts(i)?)?
                    .iter()
                    .map(|sq| piece_at(sq))
                    .collect::<Result<Vec<_>, _>>()?;
                v.sort();
                Ok(json!(v))
            };
            let occ = if occupant.key == "empty" { Value::Null } else { json!(occupant.key) };
            json!({ "occupant": occ, "attackers": list(1)?, "defenders": list(2)? })
        }
        other => return Err(EpisodeError::Domain(format!("unsupported answer type {other}"))),
    })
}

impl Domain for ChessQa {
    type Case = ChessQaCase;
    type State = ChessQaState;
    type View = QaView;

    fn name(&self) -> &'static str {
        "chess_qa"
    }
    fn version(&self) -> &'static str {
        "chess_qa-1"
    }
    fn spaces(&self) -> Vec<Space> {
        vec![PIECE_SPACE, SQUARE_SPACE, MOVE_SPACE]
    }

    /// An item of the bank, redrawn until its key falls in `split`.
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> ChessQaCase {
        assert!(!self.bank.is_empty(), "chess_qa: empty bank");
        for _ in 0..100_000 {
            let case = ChessQaCase::from_item(&self.bank[rng.random_range(0..self.bank.len())]);
            if split_of(self.key(&case)) == split {
                return case;
            }
        }
        panic!("chess_qa: the bank has no item in the requested split");
    }

    fn key(&self, c: &ChessQaCase) -> u64 {
        let text = format!("{}|{}|{}|{}", c.fen, c.moves.join(" "), c.task, c.query);
        hash_seq(0xC4E5_9A, text.bytes().map(|b| b as u64))
    }

    fn initial(&self, _case: &ChessQaCase) -> ChessQaState {
        ChessQaState::default()
    }

    /// Empty once answered, or if the case does not parse.
    fn questions(&self, case: &ChessQaCase, s: &ChessQaState) -> Questions {
        if s.predicted.is_some() {
            return Vec::new();
        }
        case.position().and_then(|pos| questions_of(case, &pos)).unwrap_or_default()
    }

    fn transition(&self, case: &ChessQaCase, s: &ChessQaState, a: &Answers) -> Result<ChessQaState, EpisodeError> {
        let pos = case.position().map_err(EpisodeError::Domain)?;
        let qs = self.questions(case, s);
        let predicted = assemble(case, &pos, &qs, a)?;
        Ok(ChessQaState { predicted: Some(predicted) })
    }

    fn view(&self, case: &ChessQaCase, _s: &ChessQaState) -> QaView {
        let pos = case.position().expect("a case's position parses");
        QaView {
            tokens: encode(&pos, 0, true).to_tokens(),
            fen: modgrad_chess::encode::to_fen(&pos),
            task: case.task.clone(),
            query: case.query.clone(),
        }
    }

    fn outcome(&self, case: &ChessQaCase, s: &ChessQaState, _ended: Ending) -> Outcome {
        let score = match &s.predicted {
            Some(p) if grade(&case.item(), p) => 1.0,
            _ => 0.0,
        };
        Outcome { score, facts: json!({ "task": case.task, "predicted": s.predicted, "answer": case.answer }) }
    }
}

impl TokenDomain for ChessQa {
    fn token_spec(&self, space: &str) -> Option<TokenSpec> {
        let space = self.spaces().into_iter().find(|s| s.name == space)?;
        Some(TokenSpec {
            space,
            vocab: modgrad_chess::encode::TOKEN_VOCAB as usize,
            seq_len: modgrad_chess::encode::NUM_TOKENS,
        })
    }
}

fn clamp_level(n: u64, levels: u32) -> usize {
    (n as usize).min(levels as usize - 1)
}

/// The teacher: answers from `curriculum::answer` on the view's position and
/// query, driven by the questions' ids and shapes only.
#[derive(Clone, Copy, Debug, Default)]
pub struct OracleQaDecider;

impl Decider<QaView> for OracleQaDecider {
    fn name(&self) -> String {
        "oracle".into()
    }
    fn decide(&mut self, view: &QaView, q: &Questions) -> Result<Answers, EpisodeError> {
        let derr = |m: String| EpisodeError::Decider(m);
        let pos = parse_fen(&view.fen).map_err(derr)?;
        let ans = oracle_answer(&view.task, &pos, &view.query).map_err(EpisodeError::Decider)?;
        let strings = |v: &Value| -> Vec<String> {
            v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
        };
        let bad = |id: &str| EpisodeError::Decider(format!("cannot answer question {id}"));
        let onehot = |options: &[Opt], key: &str, id: &str| -> Result<Answer, EpisodeError> {
            let pick = options.iter().position(|o| o.key == key).ok_or_else(|| bad(id))?;
            Ok(super::chess_game::one_hot_choice(pick, options.len()))
        };
        let subset = |options: &[Opt], keys: &[String]| Answer::Subset {
            probs: options.iter().map(|o| keys.contains(&o.key) as u32 as f32).collect(),
        };
        let score = |n: u64, levels: u32| {
            let l = clamp_level(n, levels);
            let mut probs = vec![0.0; levels as usize];
            probs[l] = 1.0;
            Answer::Score { level: l as u32, probs }
        };
        let mut out = Answers::new();
        for (id, question) in q {
            let a = match (id.as_str(), question) {
                (_, Question::Bool { .. }) => {
                    Answer::Bool { p: if ans.as_bool().ok_or_else(|| bad(id))? { 1.0 } else { 0.0 } }
                }
                ("answer", Question::Choice { options, .. }) => onehot(options, ans.as_str().ok_or_else(|| bad(id))?, id)?,
                ("answer", Question::Score { levels, .. }) => score(ans.as_u64().ok_or_else(|| bad(id))?, *levels),
                ("answer", Question::Subset { options, .. }) => subset(options, &strings(&ans)),
                ("white" | "black", Question::Score { levels, .. }) => {
                    score(ans[id.as_str()].as_u64().ok_or_else(|| bad(id))?, *levels)
                }
                ("occupant", Question::Choice { options, .. }) => {
                    onehot(options, ans["occupant"].as_str().unwrap_or("empty"), id)?
                }
                ("attackers" | "defenders", Question::Subset { options, .. }) => {
                    // Entries are a piece char then a square: "Ng1".
                    let sqs: Vec<String> = strings(&ans[id.as_str()]).iter().map(|e| e[1..].to_string()).collect();
                    subset(options, &sqs)
                }
                (sq, Question::Choice { options, .. }) if sq.starts_with("sq_") => {
                    let name = &sq[3..];
                    let key = strings(&ans)
                        .into_iter()
                        .find(|e| &e[1..] == name)
                        .map(|e| e[..1].to_string())
                        .unwrap_or_else(|| "empty".into());
                    onehot(options, &key, id)?
                }
                _ => return Err(bad(id)),
            };
            out.push((id.clone(), a));
        }
        Ok(out)
    }
}
