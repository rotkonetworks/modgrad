//! The collector's peak heap does not grow with the dataset: 2000 inputs peak
//! the same (within noise) as 100, and both sit inside the O(neurons x K)
//! budget. A counting allocator measures real bytes, not a formula.
//! One test per file: the counters are process-wide.

use modgrad_ctm::inspect::{inspect, BatchProbe, Config, Input, Inspectable, InspectError, Layer, Layout, Tag, TickProbe, TickSelect};
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() { let c = CUR.fetch_add(l.size(), Relaxed) + l.size(); PEAK.fetch_max(c, Relaxed); }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) { unsafe { System.dealloc(p, l) }; CUR.fetch_sub(l.size(), Relaxed); }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, n: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, n) };
        if !q.is_null() {
            let c = if n >= l.size() { CUR.fetch_add(n - l.size(), Relaxed) + (n - l.size()) } else { CUR.fetch_sub(l.size() - n, Relaxed) - (l.size() - n) };
            PEAK.fetch_max(c, Relaxed);
        }
        q
    }
}
#[global_allocator]
static A: Counting = Counting;

const D: usize = 64;

struct Noise;
impl Inspectable<u64> for Noise {
    fn layout(&self) -> Result<Layout, InspectError> { Ok(Layout { d: D, ticks: 2, readers: vec![(0, Vec::new()); D] }) }
    fn probe(&mut self, batch: &[&u64]) -> Result<BatchProbe, InspectError> {
        let ticks = (0..2).map(|t| {
            let z: Vec<f32> = batch.iter().flat_map(|&&i| (0..D).map(move |n| (((i * 2654435761 + n as u64 * 40503 + t) % 10007) as f32) / 5003.0 - 1.0)).collect();
            TickProbe { layers: vec![Layer { name: "z", width: D, data: z.clone() }], glu: Some((z.clone(), z.clone())), certainty: None, z }
        }).collect();
        Ok(BatchProbe { batch: batch.len(), d: D, ticks })
    }
}

fn peak_of(n: u64) -> usize {
    // Inputs are built before the baseline: the dataset is the caller's, not the collector's.
    let data: Vec<Input<u64>> = (0..n).map(|i| Input { tag: Tag { id: i, label: "label".into(), context: 1 }, data: i }).collect();
    let cfg = Config { top_k: 8, bins: 16, tick: TickSelect::Last, batch: 32 };
    let mut m = Noise;
    let base = CUR.load(Relaxed);
    PEAK.store(base, Relaxed);
    let ins = inspect(&mut m, &data, "m", &cfg).unwrap();
    let peak = PEAK.load(Relaxed) - base;
    // `ins` itself is part of the peak (records are O(neurons x K)).
    assert_eq!(ins.neurons.len(), D);
    peak
}

#[test]
fn peak_heap_is_flat_in_the_dataset_size() {
    let (small, big) = (peak_of(100), peak_of(2000));
    let slack = small / 20 + 4096;
    assert!(big <= small + slack, "peak grew with the dataset: {small} -> {big}");
    // Budget: records + collector, a few multiples of neurons x (2K exemplars + bins).
    let per_neuron = 2 * 8 * (std::mem::size_of::<(f32, modgrad_ctm::inspect::Exemplar)>() + 5) + 16 * 8 + 256;
    assert!(big <= 4 * D * per_neuron + 64 * 1024, "peak {big} over budget");
}
