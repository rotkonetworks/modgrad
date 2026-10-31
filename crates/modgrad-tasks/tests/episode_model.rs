//! Models as deciders: `logits_at`, `ModelDecider`, `step_examples` and `episodes bc`.

use modgrad_tasks::ctm_core::{CtmModel, CtmSize};
use modgrad_tasks::episode::*;
use modgrad_tasks::episode_model::ModelDecider;
use modgrad_tasks::model::Model;
use modgrad_tasks::nn::argmax;
use modgrad_tasks::tasks::chess_game::*;
use modgrad_tasks::transformer::{TfSize, TransformerModel};
use modgrad_tasks::{Example, Split};
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

fn rng(seed: u64) -> rand::rngs::StdRng {
    rand::rngs::StdRng::seed_from_u64(seed)
}

fn batch(n: usize, seq: usize, vocab: u32, classes: u32) -> Vec<Example> {
    let mut r = rng(3);
    (0..n)
        .map(|i| Example {
            tokens: (0..seq).map(|_| r.random_range(0..vocab)).collect(),
            target: r.random_range(0..classes),
            accept: vec![],
            key: i as u64,
            tag: 0,
        })
        .collect()
}

fn argmax_matches_predict(m: &mut dyn Model, slot: usize, b: &[Example], k_max: usize, classes: usize) {
    let preds = m.predict_all_ticks(slot, b, k_max);
    for k in 1..=k_max {
        let logits = m.logits_at(slot, b, k);
        assert_eq!(logits.len(), b.len());
        assert!(logits.iter().all(|l| l.len() == classes && l.iter().all(|x| x.is_finite())));
        let got: Vec<u32> = logits.iter().map(|l| argmax(l)).collect();
        assert_eq!(got, preds[(k - 1).min(preds.len() - 1)], "k = {k}");
    }
}

#[test]
fn ctm_logits_at_matches_predict_all_ticks() {
    let size = CtmSize { d_model: 16, d_input: 8, d_obs: 12, d_feat: 10, memory_length: 3, synapse_depth: 2 };
    let mut m = CtmModel::new(size, 1);
    let slot = m.add_task(&modgrad_tasks::TaskSpec { name: "t".into(), vocab: 6, seq_len: 5, n_classes: 7 }, 2);
    argmax_matches_predict(&mut m, slot, &batch(5, 5, 6, 7), 4, 7);
}

#[test]
fn transformer_logits_at_matches_predict_all_ticks() {
    let mut m = TransformerModel::new(TfSize { d: 8, layers: 2, heads: 2, d_feat: 6 }, 1);
    let slot = m.add_task(&modgrad_tasks::TaskSpec { name: "t".into(), vocab: 6, seq_len: 5, n_classes: 7 }, 2);
    argmax_matches_predict(&mut m, slot, &batch(5, 5, 6, 7), 3, 7);
}

fn small_chess_model() -> (CtmModel, HashMap<String, usize>) {
    let domain = ChessGame::default();
    let spec = domain.token_spec("chess_move").unwrap();
    assert_eq!((spec.space.n, spec.vocab, spec.seq_len), (1858, 144, 69));
    assert!(domain.token_spec("nope").is_none());
    let size = CtmSize { d_model: 16, d_input: 8, d_obs: 16, d_feat: 16, memory_length: 3, synapse_depth: 2 };
    let mut m = CtmModel::new(size, 1);
    let slot = m.add_task(&spec.task_spec("chess_move"), 2);
    (m, HashMap::from([("chess_move".to_string(), slot)]))
}

#[test]
fn model_decider_answers_are_valid_and_plays_legal_games() {
    let domain = ChessGame::new(40);
    let (mut m, slots) = small_chess_model();
    let case = domain.sample(&mut rng(5), Split::Eval);
    let state = domain.initial(&case);
    let qs = domain.questions(&case, &state);
    let view = domain.view(&case, &state);
    let mut d = ModelDecider::new(&mut m, slots, 3);
    let answers = d.decide(&view, &qs).unwrap();
    validate_answers(&qs, &answers).unwrap();
    let (Question::Choice { options, .. }, Answer::Choice { pick, probs }) = (&qs[0].1, &answers[0].1) else { panic!() };
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4 && probs.len() == options.len());
    assert!((0..probs.len()).all(|i| probs[i] <= probs[*pick]));
    // A whole game: every pick is legal, so the run never fails.
    let mut trace = Trace::new();
    let r = run(&domain, &case, &mut d, Limits { steps: Some(40) }, &mut trace);
    assert_ne!(r.ended, Ending::Failed, "{:?}", r.error);
    // Other question kinds and unknown spaces are errors, not panics.
    let bool_q: Questions = vec![("b".into(), Question::Bool { prompt: "?".into() })];
    assert!(matches!(d.decide(&view, &bool_q), Err(EpisodeError::Decider(m)) if m.contains("not supported yet")));
    let mut other = ModelDecider::new(&mut m, HashMap::new(), 1);
    assert!(other.decide(&view, &qs).is_err());
}

#[test]
fn step_examples_are_the_teacher_moves() {
    let domain = ChessGame::default();
    let mut r = rng(9);
    for opp in ["random", "greedy"] {
        let mut case = domain.sample(&mut r, Split::Train);
        case.opponent = opp.into();
        let mut d = PolicyDecider::new(baseline_policy("greedy", 4).unwrap());
        let mut trace = Trace::new();
        run(&domain, &case, &mut d, Limits { steps: Some(60) }, &mut trace);
        let ex = step_examples(&domain, &trace, "chess_move").unwrap();
        // The teacher's moves, from the recorded questions and answers.
        let mut want = Vec::new();
        let mut qs = None;
        for e in &trace.entries {
            match e {
                Entry::Questions { questions, .. } => qs = Some(questions.clone()),
                Entry::Answers { answers, .. } => {
                    let (Question::Choice { options, .. }, Answer::Choice { pick, .. }) = (&qs.take().unwrap()[0].1, &answers[0].1) else { panic!() };
                    want.push(options[*pick].clone());
                }
                _ => {}
            }
        }
        assert!(!ex.is_empty());
        assert_eq!(ex.len(), want.len());
        let mut state = domain.initial(&case);
        for (i, (e, w)) in ex.iter().zip(&want).enumerate() {
            assert_eq!((e.target, &e.accept[..], e.tag as usize, e.tokens.len()), (w.class, &[w.class][..], i, 69));
            // The target is a legal class at that position, and the tokens are its view.
            let Question::Choice { options, .. } = &domain.questions(&case, &state)[0].1 else { panic!() };
            assert!(options.iter().any(|o| o.class == e.target));
            assert_eq!(e.tokens, domain.view(&case, &state).tokens);
            let a = vec![("move".to_string(), one_hot_choice(options.iter().position(|o| o.class == w.class).unwrap(), options.len()))];
            state = domain.transition(&case, &state, &a).unwrap();
        }
        assert_eq!(ex.iter().map(|e| e.key).collect::<std::collections::HashSet<_>>().len(), ex.len());
        assert!(step_examples(&domain, &trace, "other_space").unwrap().is_empty());
    }
}

#[test]
fn bc_smoke() {
    let out = std::env::temp_dir().join(format!("bc_smoke_{}", std::process::id()));
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_episodes"))
        .args(["bc", "--teacher", "greedy", "--games", "2", "--eval-games", "2", "--k", "2", "--steps", "3"])
        .args(["--batch", "8", "--size", "s", "--seed", "1", "--max-plies", "30", "--out"])
        .arg(&out)
        .env("MODGRAD_BACKEND", "cpu")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["match_by_tick"].as_array().unwrap().len(), 2);
    assert!(v["strength"]["vs_random"]["model_k2"]["outcome_mean"].is_number());
    assert!(v["strength"]["vs_greedy"]["teacher"].is_number());
    assert!(std::fs::read_dir(&out).unwrap().count() >= 2);
    std::fs::remove_dir_all(&out).ok();
}
