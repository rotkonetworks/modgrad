//! Optional Syzygy tablebase probing (feature `syzygy`, off by default).
//! Tablebase files are not shipped; point [`Tablebase::open`] at a directory.

use shakmaty::{Chess, Move};
use shakmaty_syzygy::{Tablebase as Tb, Wdl};

pub struct Tablebase(Tb<Chess>);

impl Tablebase {
    pub fn open(dir: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        let mut tb = Tb::new();
        tb.add_directory(dir)?;
        Ok(Tablebase(tb))
    }
    pub fn max_pieces(&self) -> usize {
        self.0.max_pieces()
    }
    /// WDL for the side to move (-2 loss .. 2 win), if the position is covered.
    pub fn wdl(&self, pos: &Chess) -> Option<i32> {
        self.0.probe_wdl_after_zeroing(pos).ok().map(|w: Wdl| w as i32)
    }
    pub fn best_move(&self, pos: &Chess) -> Option<Move> {
        self.0.best_move(pos).ok().flatten().map(|(m, _)| m)
    }
}
