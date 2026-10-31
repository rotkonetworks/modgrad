//! Chess episodes: the `chess_game` and `chess_qa` domains.

use modgrad_chess::curriculum::verify;
use modgrad_chess::encode::parse_fen;
use modgrad_chess::shakmaty::Position;
use modgrad_chess::vocab;
use modgrad_tasks::episode::*;
use modgrad_tasks::tasks::chess_game::*;
use modgrad_tasks::tasks::chess_qa::*;
use modgrad_tasks::Split;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;

fn rng(seed: u64) -> rand::rngs::StdRng {
    rand::rngs::StdRng::seed_from_u64(seed)
}

fn decider(name: &str, seed: u64) -> PolicyDecider {
    PolicyDecider::new(baseline_policy(name, seed).unwrap())
}

fn play(domain: &ChessGame, case: &ChessGameCase, d: &mut dyn Decider<ChessView>) -> (RunResult<ChessGameState>, Trace) {
    let mut trace = Trace::new();
    let r = run(domain, case, d, Limits { steps: Some(case.max_plies as usize) }, &mut trace);
    (r, trace)
}

fn case_with(domain: &ChessGame, seed: u64, side: &str, opponent: &str) -> ChessGameCase {
    let mut c = domain.sample(&mut rng(seed), Split::Train);
    c.side = side.into();
    c.opponent = opponent.into();
    c
}

#[test]
fn options_are_exactly_the_legal_moves() {
    let domain = ChessGame::default();
    let mut r = rng(1);
    let mut checked = 0;
    for i in 0..60u64 {
        let case = domain.sample(&mut r, if i % 2 == 0 { Split::Train } else { Split::Eval });
        // Walk a random game and check every state on the way.
        let mut state = domain.initial(&case);
        for _ in 0..40 {
            let qs = domain.questions(&case, &state);
            if qs.is_empty() {
                assert_ne!(state.status, "playing");
                break;
            }
            assert!(validate_questions(&domain.spaces(), &qs).is_ok());
            let [(id, Question::Choice { space, options, .. })] = qs.as_slice() else { panic!("one Choice") };
            assert_eq!((id.as_str(), space.name, space.n), ("move", "chess_move", 1858));
            let pos = parse_fen(&state.fen).unwrap();
            let legal = vocab::legal_indexed(&pos);
            assert_eq!(options.len(), legal.len());
            let got: HashSet<(u32, String)> = options.iter().map(|o| (o.class, o.key.clone())).collect();
            let want: HashSet<(u32, String)> =
                legal.iter().map(|(c, m)| (*c as u32, modgrad_chess::uci_str(*m))).collect();
            assert_eq!(got, want);
            assert!(options.windows(2).all(|w| w[0].class < w[1].class));
            assert!(options.iter().all(|o| !o.text.is_empty()));
            let view = domain.view(&case, &state);
            assert_eq!(view.tokens.len(), 69);
            let pick = r.random_range(0..options.len());
            let a = vec![("move".to_string(), one_hot_choice(pick, options.len()))];
            state = domain.transition(&case, &state, &a).unwrap();
            checked += 1;
        }
    }
    assert!(checked > 500, "only {checked} states checked");
}

#[test]
fn full_game_replays_and_forks() {
    let domain = ChessGame::default();
    let case = case_with(&domain, 3, "white", "greedy");
    let (r, trace) = play(&domain, &case, &mut decider("random", 7));
    assert_eq!(r.ended, Ending::Done, "{:?}", r.error);
    assert!(r.steps > 6, "game too short to fork: {} steps", r.steps);
    assert!(r.outcome.facts["plies"].as_u64().unwrap() >= r.steps as u64);

    // Replay with no fork matches exactly.
    let (r2, trace2) = replay(&domain, &trace, None).unwrap();
    assert_eq!(r2.state, r.state);
    assert_eq!(r2.outcome, r.outcome);
    assert_eq!(r2.ended, Ending::Done);
    let moves = |t: &Trace| -> Vec<Answers> {
        t.entries.iter().filter_map(|e| if let Entry::Answers { answers, .. } = e { Some(answers.clone()) } else { None }).collect()
    };
    assert_eq!(moves(&trace), moves(&trace2));

    // Fork at step 6 with another decider: same up to there, different after.
    let mut other = decider("greedy", 99);
    let (rf, tf) = replay(&domain, &trace, Some((6, &mut other))).unwrap();
    let states = |t: &Trace| -> Vec<serde_json::Value> {
        t.entries.iter().filter_map(|e| if let Entry::State { state, .. } = e { Some(state.clone()) } else { None }).collect()
    };
    let (a, b) = (states(&trace), states(&tf));
    assert_eq!(a[..=6], b[..=6], "states up to the fork step are the recorded ones");
    assert_ne!(a, b, "the fork must diverge after step 6");
    let repeated: Vec<bool> = tf
        .entries
        .iter()
        .filter_map(|e| if let Entry::Answers { repeated, .. } = e { Some(*repeated) } else { None })
        .collect();
    assert!(repeated[..6].iter().all(|r| *r) && repeated[6..].iter().all(|r| !*r));
    assert_eq!(rf.ended, Ending::Done, "{:?}", rf.error);
}

#[test]
fn opening_opponent_and_black_side() {
    let domain = ChessGame::default();
    for seed in 0..6 {
        let mut case = case_with(&domain, 20 + seed, "black", "random");
        case.start_fen = modgrad_chess::encode::to_fen(&modgrad_chess::shakmaty::Chess::default());
        let s = domain.initial(&case);
        assert_eq!(s.ply, 1, "the opponent opens");
        let pos = parse_fen(&s.fen).unwrap();
        assert_eq!(pos.turn(), modgrad_chess::shakmaty::Color::Black);
        let (r, trace) = play(&domain, &case, &mut decider("greedy", 5));
        assert_eq!(r.ended, Ending::Done);
        let (r2, _) = replay(&domain, &trace, None).unwrap();
        assert_eq!(r2.state, r.state);
    }
}

#[test]
fn trace_jsonl_round_trips() {
    let domain = ChessGame::default();
    let case = case_with(&domain, 11, "black", "random");
    let (_, trace) = play(&domain, &case, &mut decider("greedy", 1));
    let text = trace.to_jsonl();
    let back = Trace::from_jsonl(&text, &domain.spaces()).unwrap();
    assert_eq!(back, trace);
    assert_eq!(back.to_jsonl(), text);
    // And the read trace replays.
    assert!(replay(&domain, &back, None).is_ok());
}

#[test]
fn greedy_beats_random_opponent() {
    let domain = ChessGame::default();
    let mut r = rng(5);
    let mut total = 0.0f32;
    for i in 0..20u64 {
        let mut case = domain.sample(&mut r, Split::Train);
        case.opponent = "random".into();
        let (res, _) = play(&domain, &case, &mut decider("greedy", 100 + i));
        assert_eq!(res.ended, Ending::Done, "{:?}", res.error);
        total += res.outcome.score;
    }
    let mean = total / 20.0;
    assert!(mean > 0.6, "greedy vs random mean outcome {mean}");
}

#[test]
fn sample_respects_the_split() {
    let domain = ChessGame::default();
    let mut r = rng(8);
    for _ in 0..40 {
        for split in [Split::Train, Split::Eval] {
            let c = domain.sample(&mut r, split);
            assert_eq!(modgrad_tasks::split_of(domain.key(&c)), split);
        }
    }
}

fn run_qa(domain: &ChessQa, case: &ChessQaCase, d: &mut dyn Decider<QaView>) -> (RunResult<ChessQaState>, Trace) {
    let mut trace = Trace::new();
    let r = run(domain, case, d, Limits { steps: Some(4) }, &mut trace);
    (r, trace)
}

/// Oracle answers with every probability inverted: always wrong.
struct Wrong(OracleQaDecider);

impl Decider<QaView> for Wrong {
    fn name(&self) -> String {
        "wrong".into()
    }
    fn decide(&mut self, view: &QaView, q: &Questions) -> Result<Answers, EpisodeError> {
        let good = self.0.decide(view, q)?;
        Ok(good
            .into_iter()
            .map(|(id, a)| {
                let a = match a {
                    Answer::Bool { p } => Answer::Bool { p: 1.0 - p },
                    Answer::Choice { pick, probs } => {
                        let n = probs.len();
                        let pick = (pick + 1) % n;
                        let mut p = vec![0.0; n];
                        p[pick] = 1.0;
                        Answer::Choice { pick, probs: p }
                    }
                    Answer::Subset { probs } => Answer::Subset { probs: probs.iter().map(|p| 1.0 - p).collect() },
                    Answer::Score { level, probs } => {
                        let n = probs.len() as u32;
                        let level = (level + 1) % n;
                        let mut p = vec![0.0; n as usize];
                        p[level as usize] = 1.0;
                        Answer::Score { level, probs: p }
                    }
                };
                (id, a)
            })
            .collect())
    }
}

#[test]
fn qa_oracle_gets_every_task_right() {
    let domain = ChessQa::new(800, 3);
    let mut r = rng(4);
    let mut tasks = HashSet::new();
    let mut types = HashSet::new();
    for i in 0..200 {
        let case = domain.sample(&mut r, if i % 4 == 0 { Split::Eval } else { Split::Train });
        assert!(verify(&case.item()).unwrap(), "{case:?}");
        tasks.insert(case.task.clone());
        types.insert(case.answer_type.clone());

        let (res, trace) = run_qa(&domain, &case, &mut OracleQaDecider);
        assert_eq!(res.ended, Ending::Done, "{}: {:?}", case.task, res.error);
        assert_eq!(res.steps, 1);
        assert_eq!(res.outcome.score, 1.0, "{}: {:?}", case.task, res.outcome.facts);
        // Round trip and replay.
        let back = Trace::from_jsonl(&trace.to_jsonl(), &domain.spaces()).unwrap();
        assert_eq!(back, trace);
        let (r2, _) = replay(&domain, &back, None).unwrap();
        assert_eq!(r2.outcome, res.outcome);

        let (bad, _) = run_qa(&domain, &case, &mut Wrong(OracleQaDecider));
        assert_eq!(bad.ended, Ending::Done, "{}: {:?}", case.task, bad.error);
        assert_eq!(bad.outcome.score, 0.0, "{}: {:?}", case.task, bad.outcome.facts);
    }
    assert_eq!(tasks.len(), 13, "task types covered: {tasks:?}");
    assert_eq!(types.len(), 8, "answer types covered: {types:?}");
}

#[test]
fn qa_unanswered_scores_zero_and_split_holds() {
    let domain = ChessQa::new(400, 5);
    let mut r = rng(6);
    for split in [Split::Train, Split::Eval] {
        let case = domain.sample(&mut r, split);
        assert_eq!(modgrad_tasks::split_of(domain.key(&case)), split);
        let s = domain.initial(&case);
        assert_eq!(domain.outcome(&case, &s, Ending::StepLimit).score, 0.0);
    }
}
