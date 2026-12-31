//! K2: deterministic priority-flood watershed on edge strength `s`
//! (paper §3.2, Appendix A.2).
//!
//! Seeds are the local minima of `s` under 4-connectivity. A plateau of
//! equal-valued minima (4-connected, equal `s`) is a single seed basin,
//! not one label per pixel. From the seeds the flood grows through a
//! priority queue ordered by `(s, insertion sequence)`: the lowest edge
//! strength floods first, and ties break by insertion order, so the
//! result is fully deterministic for a given input. A pixel adopts the
//! label of the neighbour that first reaches it through the lowest
//! `s`-path, which makes ridges (high `s`) the basin boundaries.
//!
//! Panics on zero dimensions, a length mismatch, or non-finite `s`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Queue entry: popped in ascending `(s, seq)` order.
struct Entry {
    s: f64,
    seq: u64,
    idx: usize,
    label: u32,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.s.total_cmp(&other.s) == Ordering::Equal
            && self.seq == other.seq
            && self.idx == other.idx
            && self.label == other.label
    }
}

impl Eq for Entry {}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.s
            .total_cmp(&other.s)
            .then_with(|| self.seq.cmp(&other.seq))
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn neighbours(idx: usize, w: usize, h: usize) -> [Option<usize>; 4] {
    let (x, y) = (idx % w, idx / w);
    [
        if x > 0 { Some(idx - 1) } else { None },
        if x + 1 < w { Some(idx + 1) } else { None },
        if y > 0 { Some(idx - w) } else { None },
        if y + 1 < h { Some(idx + w) } else { None },
    ]
}

/// `true` for each pixel that is a local minimum of `s` under
/// 4-connectivity: `s[i] <= s[n]` for every existing neighbour `n`.
/// Panics like [`watershed`].
pub fn local_minima_mask(s: &[f64], w: usize, h: usize) -> Vec<bool> {
    check(s, w, h);
    s.iter()
        .enumerate()
        .map(|(idx, &v)| {
            neighbours(idx, w, h)
                .into_iter()
                .flatten()
                .all(|n| v <= s[n])
        })
        .collect()
}

/// Priority-flood watershed of `s` (row-major, `w * h` entries).
/// Returns dense `u32` labels `0..k-1`, assigned in scan order of each
/// seed basin's first pixel. Every pixel receives a label.
pub fn watershed(s: &[f64], w: usize, h: usize) -> Vec<u32> {
    check(s, w, h);
    let mask = local_minima_mask(s, w, h);
    let mut labels = vec![u32::MAX; w * h];
    let mut seen = vec![false; w * h];
    let mut next_id = 0u32;

    // Seed basins: 4-connected components of equal-valued local minima.
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        let v = s[start];
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(idx) = stack.pop() {
            labels[idx] = next_id;
            for n in neighbours(idx, w, h).into_iter().flatten() {
                if !seen[n] && mask[n] && s[n] == v {
                    seen[n] = true;
                    stack.push(n);
                }
            }
        }
        next_id += 1;
    }

    // Priority flood from every seed frontier.
    let mut heap: BinaryHeap<std::cmp::Reverse<Entry>> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut push = |heap: &mut BinaryHeap<std::cmp::Reverse<Entry>>, idx: usize, label: u32| {
        heap.push(std::cmp::Reverse(Entry {
            s: s[idx],
            seq,
            idx,
            label,
        }));
        seq += 1;
    };
    for idx in 0..w * h {
        if labels[idx] != u32::MAX {
            for n in neighbours(idx, w, h).into_iter().flatten() {
                if labels[n] == u32::MAX {
                    push(&mut heap, n, labels[idx]);
                }
            }
        }
    }
    while let Some(std::cmp::Reverse(e)) = heap.pop() {
        if labels[e.idx] != u32::MAX {
            continue;
        }
        labels[e.idx] = e.label;
        for n in neighbours(e.idx, w, h).into_iter().flatten() {
            if labels[n] == u32::MAX {
                push(&mut heap, n, e.label);
            }
        }
    }
    debug_assert!(labels.iter().all(|&l| l != u32::MAX));
    labels
}

fn check(s: &[f64], w: usize, h: usize) {
    assert!(w > 0 && h > 0, "watershed: dimensions must be non-zero");
    assert_eq!(s.len(), w * h, "watershed: s.len() must equal w * h");
    assert!(
        s.iter().all(|v| v.is_finite()),
        "watershed: s must be finite"
    );
}
