//! modgrad-chess: chess gym + data infrastructure for training modgrad brains
//! with the "Queen" recipe (Bhaskar, Cheng, Chen, arXiv 2610.03695).
//!
//! Reference implementation consulted (Apache-2.0, Python, not copied):
//! the official Queen release (`eval/`, `datagen/tasks/`, `datagen/self_distill/`).
//! Places where logic was ported are marked "Queen ref:" in comments.
//!
//! Modules:
//! * [`vocab`]       fixed 1858-entry POV move vocabulary
//! * [`encode`]      FEN -> 64 square tokens + meta (absolute or POV frame); Lc0 112-plane input
//! * [`bt5`]         CPU forward of the Lc0 BT5 board encoder (Queen HCE-4 release), per-layer states
//! * [`env`]         gym env (reset/legal_actions/step), rayon-batched
//! * [`eval`]        evaluator trait, win-probability model, material search, pool
//! * [`engine`]      UCI subprocess wrapper (Stockfish)
//! * [`judge`]       verifier: `is_mistake`, `blundercheck`, restricted comparisons
//! * [`pgn`]         streaming PGN reader (SAN movetext to legal UCI moves)
//! * [`policy`]      `Policy` trait (+ optional trace hooks) and baselines
//! * [`elo`]         match play, MLE ratings with anchors, rollout regret
//! * [`faithfulness`] trace mask/swap intervention eval
//! * [`curriculum`]  verified QA generator (4 stages, 13 task types)
//! * [`distill`]     search-distillation data mining (Algorithm 1)
//! * `queen`         (feature `queen`) Queen HCE-4 full model: BT5 + bridge + SmolLM3, prompt rendering

pub mod bt5;
pub mod curriculum;
pub mod distill;
pub mod elo;
pub mod encode;
pub mod engine;
pub mod env;
pub mod eval;
pub mod faithfulness;
pub mod judge;
pub mod pgn;
pub mod policy;
#[cfg(feature = "queen")]
pub mod queen;
#[cfg(feature = "syzygy")]
pub mod tablebase;
pub mod vocab;

pub use shakmaty;

/// Standard UCI string of a move (`e1g1` for castling).
pub fn uci_str(m: shakmaty::Move) -> String {
    engine::uci_string(m)
}

/// Parse a UCI move in `pos`.
pub fn parse_uci(pos: &shakmaty::Chess, s: &str) -> Option<shakmaty::Move> {
    s.parse::<shakmaty::uci::UciMove>().ok()?.to_move(pos).ok()
}
