//! Slot index: an approximate, corpus-free n-gram → next-token index over a
//! large token corpus, and its causal streaming twin. A port of the n-gram
//! hint index of Brunborg's "n-gram hinted LM" record
//! (brunborg.com/n-gram-hinted-lm; reference `exact_match/src/slot.rs`,
//! `stream.rs`, `lib.rs`).
//!
//! Unlike [`crate::ngram_hints`] (one top continuation per n-gram), a lookup
//! here returns a *row*: every stored continuation of the longest matching
//! context, with counts, so a backbone can read the count-weighted mean of
//! the candidates' embeddings, not a single guess.
//!
//! # Entries
//!
//! [`SlotIndex`] stores one `u64` per corpus position (a context end with a
//! next token):
//!
//! ```text
//! bits  0..16  next token
//! bits 16..28  fingerprint of tokens 7..10 before the context end  (level 10)
//! bits 28..34  fingerprint of tokens 9..20 before the context end  (level 20)
//! bits 34..64  30-bit check of the key, the last MIN = 6 tokens
//! ```
//!
//! The key's partition field (14 bits) picks a partition, the check's top
//! bits the entry's home bucket `b1` in it; the second bucket `b2` is a
//! Fibonacci hash of the check. A bucket holds `slots` entries; `slots` is
//! chosen from the corpus size so the table is about [`LOAD`] full
//! (`ceil(N / (buckets · 0.8) / 8) · 8`, at least 8). An entry goes to `b1`
//! while it has room, else `b2`, else it is dropped: a hot key keeps at most
//! `2 · slots` entries.
//!
//! The hash is bit-identical to the reference's AVX-512 IFMA hash: 3-token
//! words (16-bit lanes plus a copy of the first token, as IFMA reads 52
//! bits) folded by multiply-add mod 2⁵², constants from splitmix64. The
//! scalar form is the definition; an AVX-512 (IFMA + VBMI) path, a port of
//! the reference's, is used when the CPU has it and is tested equal.
//!
//! # Lookup and rows
//!
//! A query position's context is its segment's tokens through it: a segment
//! starts at the query sequence's start and at every `separator` token (the
//! separator is the first token of its segment). Positions with fewer than
//! 6 tokens of segment get no row, and the levels a match may reach are
//! those no longer than the segment (tokens before the segment are padded
//! with [`STOP`], as in the reference). Among the bucket entries whose check
//! equals the query's, a candidate's depth is the run of agreeing
//! fingerprints (level 10, then 20); the row is the candidates at the best
//! depth: depth 0 = 6-gram, 1 = 10-gram, 2 = 20-gram.
//!
//! The *build* does not segment: like the reference, it hashes every
//! position of each stream, across separators; tokens before a stream's
//! start are [`STOP`].
//!
//! A row's cell (the reference's `CELLS = 168`, of which 0 and 42..168 occur):
//!
//! ```text
//! cell = ((1 + depth) · 7 + count_bin) · 6 + purity_bin     0 = no match
//! count_bin  = #{c ∈ [2, 3, 5, 9, 17, 33] : c ≤ total}
//! purity_bin = #{p ∈ [.3, .5, .7, .85, .95] : p ≤ top / total}
//! ```
//!
//! where `total` is the number of candidates and `top` the largest count of
//! one token.
//!
//! # Approximation
//!
//! Exact up to: (1) hot keys keep their first `2 · slots` entries in corpus
//! order; (2) a fingerprint agrees by chance with probability 2⁻¹² (level
//! 10) and then 2⁻⁶ (level 20), so a candidate can be placed one level too
//! deep (never too shallow); (3) two keys share partition and check with
//! probability ~2⁻⁴⁴.
//!
//! # Build memory
//!
//! The table is `buckets · slots · 8` bytes (2²⁸ buckets: 16 GiB at 1B
//! tokens, 8 slots; 48 GiB at 4B, 24 slots). Entries are gathered by
//! partition in passes over the corpus, each keeping only a range of
//! partitions, so the transient arena is about `N · 8 / passes` bytes,
//! `passes = ceil(N · 8 / arena_bytes)`. Peak ≈ table + arena + the corpus.
//!
//! # Deviations from the reference
//!
//! - Placement order is corpus order (streams in order, positions in
//!   order): deterministic and independent of the thread count. The
//!   reference places thread by thread over interleaved 64K-token pieces,
//!   so which entries of a hot key survive depends on its thread count.
//! - No huge pages, non-temporal stores or write-combining bursts: the
//!   build is plain rayon over contiguous lanes, in multiple passes.
//! - The table may be smaller than 2¹⁴ × 2¹⁴ buckets ([`SlotConfig`]'s bits,
//!   for tests); at 14/14 it is the reference's layout.
//! - [`StreamIndex`] keys occurrences on the exact 6 tokens (the reference
//!   uses a 30-bit tag and skips collisions inside its 96), so its 96 are 96
//!   true occurrences. It is a hash map (~100 B per occurrence), meant for
//!   training streams up to ~10⁸ tokens, not the reference's sort-based
//!   phased build.

use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;

/// Tokens of the key (the last MIN tokens of a context).
pub const MIN: usize = 6;
/// Match lengths beyond the key, compared by fingerprint.
pub const LEVELS: [usize; 2] = [10, 20];
/// Padding before a stream's or segment's start; not a valid token.
pub const STOP: u16 = u16::MAX;
/// Lower edges of the count bins after the first.
pub const COUNTS: [u32; 6] = [2, 3, 5, 9, 17, 33];
/// Lower edges of the purity bins after the first.
pub const PURITIES: [f64; 5] = [0.3, 0.5, 0.7, 0.85, 0.95];
/// Cell ids are `0..CELLS` (0 = no match).
pub const CELLS: usize = (LEVELS.len() + 2) * (COUNTS.len() + 1) * (PURITIES.len() + 1);
/// Target entries per slot when `slots` is derived from the corpus size.
pub const LOAD: f64 = 0.8;
/// Occurrences a [`StreamIndex`] position is resolved against, the most recent.
pub const STREAM_CAP: usize = 96;

const BACK: usize = LEVELS[1];
const PART_FIELD: u32 = 14; // the key's partition field
const CHECK_SHIFT: u32 = 34;
const KBITS: u32 = 64 - CHECK_SHIFT;
const MASK52: u64 = (1 << 52) - 1;
const K0: u64 = 0x9e37_79b9_7f4a_7c15;
const FP_SHIFTS: [u32; 2] = [16, 28];
const FP_BITS: [u32; 2] = [12, 6];

/// splitmix64's output at `x` (golden-ratio increment, then the finalizer).
const fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The reference's odd 52-bit multipliers (0-1 key words, 8 the key's high
/// products, 2-3 level 10, 4-7 level 20) and 52-bit addends (key, 10, 20).
const M52: [u64; 9] = {
    let mut m = [0u64; 9];
    let mut i = 0;
    while i < 9 { m[i] = (splitmix(0x1f3a_0000 + i as u64) >> 12) | 1; i += 1; }
    m
};
const A52: [u64; 3] = [splitmix(0x2e4b_0000) >> 12, splitmix(0x2e4b_0001) >> 12, splitmix(0x2e4b_0002) >> 12];

/// `vpmadd52luq`: acc + low 52 bits of (w mod 2⁵²) · m.
#[inline(always)]
fn lo52(acc: u64, w: u64, m: u64) -> u64 { acc.wrapping_add(((w & MASK52) as u128 * m as u128) as u64 & MASK52) }
/// `vpmadd52huq`: acc + high 52 bits of (w mod 2⁵²) · m.
#[inline(always)]
fn hi52(acc: u64, w: u64, m: u64) -> u64 { acc.wrapping_add((((w & MASK52) as u128 * m as u128) >> 52) as u64) }

/// The entry (next token 0) and 14-bit partition field of a context whose
/// last 20 tokens are `win` (`win[k]` = token k + 1 before the end, STOP
/// where there is none).
#[inline(always)]
fn hash_window(win: &[u64; BACK]) -> (u64, u32) {
    // Word o: tokens o + 3, o + 2, o + 1 before the end, then o + 3 again.
    let w = |o: usize| win[2 + o] | win[1 + o] << 16 | win[o] << 32 | win[2 + o] << 48;
    let (w0, w3) = (w(0), w(3));
    let high = hi52(hi52(0, w0, M52[0]), w3, M52[1]);
    let key = lo52(lo52(lo52(A52[0], w0, M52[0]), w3, M52[1]), high, M52[8]);
    let f10 = lo52(lo52(A52[1], w(6), M52[2]), w(7), M52[3]);
    let f20 = lo52(lo52(lo52(lo52(A52[2], w(8), M52[4]), w(11), M52[5]), w(14), M52[6]), w(17), M52[7]);
    let check = (key >> 8) & ((1 << KBITS) - 1);
    let e = check << CHECK_SHIFT | ((f10 >> 40) & 0xfff) << FP_SHIFTS[0] | ((f20 >> 46) & 0x3f) << FP_SHIFTS[1];
    (e, ((key >> 38) & ((1 << PART_FIELD) - 1)) as u32)
}

/// [`hash_window`] of the context ending before `t[end]`, tokens before
/// `lo` read as STOP.
#[inline(always)]
fn hash_at(t: &[u16], end: usize, lo: usize) -> (u64, u32) {
    let mut win = [STOP as u64; BACK];
    for (k, w) in win.iter_mut().enumerate() {
        if end >= lo + k + 1 { *w = t[end - 1 - k] as u64; } else { break; }
    }
    hash_window(&win)
}

#[inline(always)]
fn check(e: u64) -> u64 { e >> CHECK_SHIFT }

/// How many of the first `levels` fingerprints agree in a row between two
/// entries that differ by `d`.
#[inline(always)]
fn agree(levels: usize, d: u64) -> usize {
    (0..levels).take_while(|&k| (d >> FP_SHIFTS[k]) & ((1 << FP_BITS[k]) - 1) == 0).count()
}

/// Levels whose length fits in `c` tokens of context.
#[inline(always)]
fn levels_within(c: usize) -> usize { LEVELS.iter().filter(|&&l| l <= c).count() }

/// One candidate continuation of a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Candidate {
    pub token: u32,
    pub count: u32,
}

/// Rows of a run of positions, flat: position `i`'s candidates (sorted by
/// token) are `cands[offsets[i]..offsets[i + 1]]`; `cells[i] == 0` means no
/// match (and no candidates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HintRows {
    pub cells: Vec<u16>,
    pub offsets: Vec<u32>,
    pub cands: Vec<Candidate>,
}

impl Default for HintRows {
    fn default() -> Self { HintRows { cells: Vec::new(), offsets: vec![0], cands: Vec::new() } }
}

impl HintRows {
    fn new() -> Self { Self::default() }
    fn push_none(&mut self) { self.cells.push(0); self.offsets.push(self.cands.len() as u32); }
    pub fn len(&self) -> usize { self.cells.len() }
    pub fn is_empty(&self) -> bool { self.cells.is_empty() }
    pub fn cell(&self, i: usize) -> usize { self.cells[i] as usize }
    /// 0 = 6-gram, 1 = 10-gram, 2 = 20-gram; `None` without a match.
    pub fn depth(&self, i: usize) -> Option<usize> { depth_of_cell(self.cells[i] as usize) }
    pub fn candidates(&self, i: usize) -> &[Candidate] { &self.cands[self.offsets[i] as usize..self.offsets[i + 1] as usize] }
    /// Candidates of position `i` counted with multiplicity.
    pub fn total(&self, i: usize) -> u32 { self.candidates(i).iter().map(|c| c.count).sum() }
    /// The most counted candidate (ties: the smallest token).
    pub fn top(&self, i: usize) -> Option<Candidate> {
        self.candidates(i).iter().copied().max_by(|a, b| a.count.cmp(&b.count).then(b.token.cmp(&a.token)))
    }
    fn append(&mut self, other: HintRows) {
        let base = self.cands.len() as u32;
        self.cells.extend_from_slice(&other.cells);
        self.offsets.extend(other.offsets[1..].iter().map(|&o| o + base));
        self.cands.extend(other.cands);
    }
}

/// Depth of a cell id (`None` for 0).
pub fn depth_of_cell(cell: usize) -> Option<usize> {
    (cell != 0).then(|| cell / ((COUNTS.len() + 1) * (PURITIES.len() + 1)) - 1)
}

/// Close a row from `found` (depth, next token; nonempty): keep the
/// candidates at the best depth, count them per token, push them and the cell.
fn push_row(found: &mut [(usize, u32)], rows: &mut HintRows) {
    let depth = found.iter().map(|f| f.0).max().expect("row needs candidates");
    let mut toks: Vec<u32> = found.iter().filter(|f| f.0 == depth).map(|f| f.1).collect();
    toks.sort_unstable();
    let mut top = 0u32;
    for run in toks.chunk_by(|a, b| a == b) {
        top = top.max(run.len() as u32);
        rows.cands.push(Candidate { token: run[0], count: run.len() as u32 });
    }
    let total = toks.len() as u32;
    let count = COUNTS.iter().filter(|&&c| c <= total).count();
    let purity = PURITIES.iter().filter(|&&p| p <= top as f64 / total as f64).count();
    rows.cells.push((((1 + depth) * (COUNTS.len() + 1) + count) * (PURITIES.len() + 1) + purity) as u16);
    rows.offsets.push(rows.cands.len() as u32);
}

/// Shape and memory budget of a [`SlotIndex`].
#[derive(Debug, Clone)]
pub struct SlotConfig {
    /// log2 of the partitions, ≤ 14 (the reference: 14).
    pub part_bits: u32,
    /// log2 of the buckets per partition, ≤ 14 (the reference: 14).
    pub bucket_bits: u32,
    /// Entries per bucket; `None`: from the corpus size at [`LOAD`].
    pub slots: Option<usize>,
    /// Bytes of entries gathered per build pass (the transient arena).
    pub arena_bytes: usize,
}

impl Default for SlotConfig {
    fn default() -> Self { SlotConfig { part_bits: 14, bucket_bits: 14, slots: None, arena_bytes: 8 << 30 } }
}

impl SlotConfig {
    pub fn buckets(&self) -> usize { 1 << (self.part_bits + self.bucket_bits) }
    /// Slots for a corpus of `tokens`: a multiple of 8, at least 8.
    pub fn slots_for(&self, tokens: usize) -> usize {
        self.slots.unwrap_or_else(|| ((tokens as f64 / (self.buckets() as f64 * LOAD) / 8.0).ceil() as usize * 8).max(8))
    }
    /// Table bytes for a corpus of `tokens`.
    pub fn table_bytes(&self, tokens: usize) -> usize { self.buckets() * self.slots_for(tokens) * 8 }
}

/// What a build did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotBuildStats {
    /// Positions hashed (context ends with a next token and ≥ 6 tokens before).
    pub entries: u64,
    /// Entries that found both buckets full.
    pub dropped: u64,
    pub passes: usize,
    pub slots: usize,
}

/// The index: a flat table of `partitions × buckets × slots` entries.
pub struct SlotIndex {
    part_bits: u32,
    bucket_bits: u32,
    slots: usize,
    table: Vec<u64>,
    stats: SlotBuildStats,
}

/// Calls `f(entry, partition field)` for every context end `j` in `lo..hi`
/// of stream `t` (each needs `j ≥ MIN` and a next token `t[j]`).
fn for_each_entry(t: &[u16], lo: usize, hi: usize, simd: bool, mut f: impl FnMut(u64, u32)) {
    debug_assert!(lo >= MIN && hi <= t.len());
    let mut j = lo;
    #[cfg(target_arch = "x86_64")]
    if simd {
        while j < hi.min(BACK) {
            let (e, p) = hash_at(t, j, 0);
            f(e | t[j] as u64, p);
            j += 1;
        }
        let mut e = vec![0u64; avx512::STEP];
        let mut p = vec![0u32; avx512::STEP];
        while j < hi {
            let n = avx512::STEP.min(hi - j);
            unsafe { avx512::hash_block(t, j, n, true, &mut e, &mut p) };
            for r in 0..n { f(e[r], p[r]); }
            j += n;
        }
        return;
    }
    let _ = simd;
    while j < hi {
        let (e, p) = hash_at(t, j, 0);
        f(e | t[j] as u64, p);
        j += 1;
    }
}

fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    { avx512::available() }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

impl SlotIndex {
    /// Build over `streams` (each padded with STOP before its start; contexts
    /// never span two streams). Tokens must be below [`STOP`].
    pub fn build(streams: &[&[u16]], cfg: &SlotConfig) -> Self { Self::build_with(streams, cfg, simd_available()) }

    /// [`Self::build`] from u32 tokens (each must fit below [`STOP`]); copies
    /// the corpus to u16.
    pub fn build_u32(streams: &[&[u32]], cfg: &SlotConfig) -> Self {
        let owned: Vec<Vec<u16>> = streams.iter().map(|s| s.iter().map(|&x| { assert!(x < STOP as u32, "token {x} does not fit 16 bits below STOP"); x as u16 }).collect()).collect();
        let refs: Vec<&[u16]> = owned.iter().map(|s| s.as_slice()).collect();
        Self::build(&refs, cfg)
    }

    fn build_with(streams: &[&[u16]], cfg: &SlotConfig, simd: bool) -> Self {
        assert!(cfg.part_bits <= PART_FIELD && cfg.bucket_bits <= 14 && cfg.bucket_bits >= 1, "part_bits ≤ 14, 1 ≤ bucket_bits ≤ 14");
        assert!(streams.par_iter().all(|s| s.iter().all(|&x| x != STOP)), "token {STOP} is reserved for padding");
        let tokens: usize = streams.iter().map(|s| s.len()).sum();
        let slots = cfg.slots_for(tokens);
        assert!(slots >= 1 && slots < 1 << 16, "slots {slots} out of range");
        let (parts, buckets) = (1usize << cfg.part_bits, 1usize << cfg.bucket_bits);
        let region = buckets * slots;
        let mut table = vec![0u64; parts * region];

        // Position space: the context ends of every stream, in order.
        let counts: Vec<usize> = streams.iter().map(|s| s.len().saturating_sub(MIN)).collect();
        let mut starts = vec![0usize];
        for c in &counts { starts.push(starts.last().unwrap() + c); }
        let positions = *starts.last().unwrap();
        let n_lanes = (rayon::current_num_threads() * 4).clamp(1, positions.max(1));
        let lanes: Vec<(usize, usize)> = (0..n_lanes).map(|l| (positions * l / n_lanes, positions * (l + 1) / n_lanes)).collect();
        let passes = (positions * 8).div_ceil(cfg.arena_bytes.max(1)).clamp(1, parts);
        let shift = PART_FIELD - cfg.part_bits;
        let bshift = KBITS - cfg.bucket_bits;
        // Every entry of lane (a, b), with its partition.
        let each = |(a, b): (usize, usize), f: &mut dyn FnMut(u64, usize)| {
            for (s, t) in streams.iter().enumerate() {
                let (lo, hi) = (a.max(starts[s]), b.min(starts[s + 1]));
                if lo >= hi { continue; }
                for_each_entry(t, MIN + lo - starts[s], MIN + hi - starts[s], simd, |e, p| f(e, (p >> shift) as usize));
            }
        };

        let mut dropped = 0u64;
        for pass in 0..passes {
            let (plo, phi) = (parts * pass / passes, parts * (pass + 1) / passes);
            let width = phi - plo;
            // Each lane's entries of this pass's partitions, grouped by partition (count, then scatter).
            let gathered: Vec<(Vec<usize>, Vec<u64>)> = lanes.par_iter().map(|&lane| {
                let mut off = vec![0usize; width + 1];
                each(lane, &mut |_, p| if p >= plo && p < phi { off[p - plo + 1] += 1; });
                for i in 0..width { off[i + 1] += off[i]; }
                let mut entries = vec![0u64; off[width]];
                let mut at = off.clone();
                each(lane, &mut |e, p| if p >= plo && p < phi { entries[at[p - plo]] = e; at[p - plo] += 1; });
                (off, entries)
            }).collect();
            // Place partition by partition, lanes in order: corpus order.
            dropped += table[plo * region..phi * region].par_chunks_mut(region).enumerate().map_init(
                || vec![0u16; buckets],
                |fill, (i, dst)| {
                    let mut dropped = 0u64;
                    for (off, entries) in &gathered {
                        for &e in &entries[off[i]..off[i + 1]] {
                            let c = check(e);
                            let (h1, h2) = ((c >> bshift) as usize, (c.wrapping_mul(K0) >> (64 - cfg.bucket_bits)) as usize);
                            let (f1, f2) = (fill[h1] as usize, fill[h2] as usize);
                            if f1 < slots { dst[h1 * slots + f1] = e; fill[h1] += 1; }
                            else if f2 < slots { dst[h2 * slots + f2] = e; fill[h2] += 1; }
                            else { dropped += 1; }
                        }
                    }
                    fill.fill(0);
                    dropped
                },
            ).sum::<u64>();
        }
        let stats = SlotBuildStats { entries: positions as u64, dropped, passes, slots };
        SlotIndex { part_bits: cfg.part_bits, bucket_bits: cfg.bucket_bits, slots, table, stats }
    }

    pub fn slots(&self) -> usize { self.slots }
    pub fn stats(&self) -> SlotBuildStats { self.stats }
    pub fn table_bytes(&self) -> usize { self.table.len() * 8 }

    /// Rows of every position of `tokens` (position `r`'s context is its
    /// segment through `tokens[r]`; its row guesses `tokens[r + 1]`).
    pub fn query(&self, tokens: &[u16], separator: Option<u16>) -> HintRows { self.query_range(tokens, separator, 0..tokens.len()) }

    /// Rows of the positions in `range` only, with their full context from
    /// `tokens` (so a long sequence can be queried in pieces).
    pub fn query_range(&self, tokens: &[u16], separator: Option<u16>, range: std::ops::Range<usize>) -> HintRows {
        assert!(range.end <= tokens.len());
        const PIECE: usize = 1 << 14;
        let pieces: Vec<std::ops::Range<usize>> = range.clone().step_by(PIECE).map(|a| a..(a + PIECE).min(range.end)).collect();
        let parts: Vec<HintRows> = pieces.into_par_iter().map(|p| {
            let mut rows = HintRows::new();
            let mut found = Vec::new();
            for r in p { self.row_at(tokens, separator, r, &mut found, &mut rows); }
            rows
        }).collect();
        let mut rows = HintRows::new();
        for p in parts { rows.append(p); }
        rows
    }

    fn row_at(&self, tokens: &[u16], separator: Option<u16>, r: usize, found: &mut Vec<(usize, u32)>, rows: &mut HintRows) {
        // c: tokens of r's segment through r, capped at the deepest level.
        let mut c = 0;
        while c < BACK && c <= r {
            c += 1;
            if Some(tokens[r + 1 - c]) == separator { break; }
        }
        if c < MIN { rows.push_none(); return; }
        let (e, p) = hash_at(tokens, r + 1, r + 1 - c);
        let levels = levels_within(c);
        let p = (p >> (PART_FIELD - self.part_bits)) as usize;
        let ch = check(e);
        let home = (ch >> (KBITS - self.bucket_bits)) as usize;
        let second = (ch.wrapping_mul(K0) >> (64 - self.bucket_bits)) as usize;
        let base = p << self.bucket_bits;
        found.clear();
        let mut scan = |b: usize| {
            let bucket = &self.table[(base + b) * self.slots..(base + b + 1) * self.slots];
            for &v in bucket.iter().filter(|&&v| v != 0 && check(v) == ch) { found.push((agree(levels, v ^ e), (v & 0xffff) as u32)); }
            bucket[self.slots - 1] != 0
        };
        if scan(home) && second != home { scan(second); }
        if found.is_empty() { rows.push_none(); } else { push_row(found, rows); }
    }

    /// Whether the AVX-512 hash equals the scalar one on every context of
    /// `t` (`None` if this CPU lacks AVX-512 IFMA + VBMI).
    pub fn hash_selfcheck(t: &[u16]) -> Option<bool> {
        if !simd_available() || t.len() <= MIN { return None; }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for_each_entry(t, MIN, t.len(), false, |e, p| a.push((e, p)));
        for_each_entry(t, MIN, t.len(), true, |e, p| b.push((e, p)));
        Some(a == b)
    }
}

/// A causal index over a training stream fed step by step: a step's rows
/// come from the steps before it only. A position is resolved against the
/// [`STREAM_CAP`] most recent earlier-step occurrences of its last 6
/// tokens; each occurrence's match length is the exact count of agreeing
/// tokens back from the context end, up to 20 and within both segments;
/// the row is the candidates at the deepest level reached (as
/// [`SlotIndex`]'s rows and cells).
pub struct StreamIndex {
    separator: Option<u32>,
    cap: usize,
    stream: Vec<u32>,
    /// Segment context before each stream position (≤ 20).
    ctx: Vec<u8>,
    occ: HashMap<[u32; MIN], VecDeque<u64>>,
}

impl StreamIndex {
    pub fn new(separator: Option<u32>) -> Self { Self::with_cap(separator, STREAM_CAP) }
    pub fn with_cap(separator: Option<u32>, cap: usize) -> Self {
        StreamIndex { separator, cap, stream: Vec::new(), ctx: Vec::new(), occ: HashMap::new() }
    }
    /// Tokens fed so far.
    pub fn len(&self) -> usize { self.stream.len() }
    pub fn is_empty(&self) -> bool { self.stream.is_empty() }

    /// Rows of one step's runs (each run its own segment start, e.g. one
    /// per rank), from earlier steps only; then the step joins the index.
    /// Row `r` of a run guesses `run[r + 1]`.
    pub fn step(&mut self, runs: &[&[u32]]) -> Vec<HintRows> {
        let mut bases = Vec::with_capacity(runs.len());
        let mut locals = Vec::with_capacity(runs.len());
        for run in runs {
            // ctx[g]: tokens of token g - 1's segment through g - 1 (g ≤ n).
            let mut ctx = vec![0u8; run.len() + 1];
            let mut seg = 0;
            for g in 1..=run.len() {
                if Some(run[g - 1]) == self.separator { seg = g - 1; }
                ctx[g] = (g - seg).min(BACK) as u8;
            }
            bases.push(self.stream.len());
            self.stream.extend_from_slice(run);
            self.ctx.extend_from_slice(&ctx[..run.len()]);
            locals.push(ctx);
        }
        let s = &self.stream;
        let mut out = Vec::with_capacity(runs.len());
        let mut found = Vec::new();
        for (k, run) in runs.iter().enumerate() {
            let (base, ctx) = (bases[k], &locals[k]);
            let mut rows = HintRows::new();
            for g in 1..=run.len() {
                let reach = ctx[g] as usize;
                let list = if reach >= MIN { self.occ.get(&s[base + g - MIN..base + g]) } else { None };
                let Some(list) = list else { rows.push_none(); continue };
                found.clear();
                for &c in list.iter().rev() {
                    let c = c as usize;
                    let max = reach.min(self.ctx[c] as usize);
                    let length = (0..max).find(|&n| s[c - n - 1] != s[base + g - n - 1]).unwrap_or(max);
                    debug_assert!(length >= MIN);
                    found.push((levels_within(length), s[c]));
                }
                push_row(&mut found, &mut rows);
            }
            out.push(rows);
        }
        for (k, run) in runs.iter().enumerate() {
            let (base, ctx) = (bases[k], &locals[k]);
            for g in 1..run.len() {
                if (ctx[g] as usize) < MIN { continue; }
                let list = self.occ.entry(self.stream[base + g - MIN..base + g].try_into().unwrap()).or_default();
                list.push_back((base + g) as u64);
                if list.len() > self.cap { list.pop_front(); }
            }
        }
        out
    }
}

/// The reference's hash on AVX-512 (IFMA + VBMI), 16 positions per step:
/// a port of its `Hasher`.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{A52, BACK, CHECK_SHIFT, FP_BITS, FP_SHIFTS, M52, PART_FIELD};
    use std::arch::x86_64::*;

    pub const STEP: usize = 1 << 12;

    pub fn available() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512ifma") && is_x86_feature_detected!("avx512vbmi")
    }

    struct Hasher { idx: [__m512i; 9], keep: __m512i, m10: __m512i, low: __m512i, pmask: __m512i, pidx: __m512i }

    impl Hasher {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn new() -> Self {
            // The offsets o of the permuted words; permute 8 is the next token.
            const OS: [usize; 8] = [0, 3, 6, 7, 17, 8, 11, 14];
            let idx: [__m512i; 9] = std::array::from_fn(|w| {
                let mut b = [0u8; 64];
                for k in 0..8 {
                    for i in 0..4 {
                        let at = if w < 8 { k + BACK - 3 - OS[w] + i % 3 } else { k + BACK };
                        (b[8 * k + 2 * i], b[8 * k + 2 * i + 1]) = (2 * at as u8, 2 * at as u8 + 1);
                    }
                }
                unsafe { _mm512_loadu_si512(b.as_ptr().cast()) }
            });
            Hasher {
                idx,
                keep: _mm512_set1_epi64(!((1u64 << CHECK_SHIFT) - 1) as i64),
                m10: _mm512_set1_epi64((!((1u64 << CHECK_SHIFT) - 1) | ((1u64 << FP_BITS[0]) - 1) << FP_SHIFTS[0]) as i64),
                low: _mm512_set1_epi64(0xffff),
                pmask: _mm512_set1_epi32((1 << PART_FIELD) - 1),
                pidx: _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
            }
        }

        /// The 32 tokens from BACK before context end `e0` (zeros past the end of t).
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn load(t: &[u16], e0: usize) -> __m512i {
            let start = e0 - BACK;
            let avail = t.len() - start;
            let p = unsafe { t.as_ptr().add(start) };
            if avail >= 32 { unsafe { _mm512_loadu_si512(p.cast()) } } else { unsafe { _mm512_maskz_loadu_epi16(((1u64 << avail) - 1) as u32, p.cast()) } }
        }

        #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
        unsafe fn start(&self, x: __m512i) -> [__m512i; 3] {
            [_mm512_permutexvar_epi8(self.idx[5], x), _mm512_permutexvar_epi8(self.idx[6], x), _mm512_permutexvar_epi8(self.idx[7], x)]
        }

        /// Entries of 8 context ends from x = load(t, e0) and the previous 8's words 0, 3, 6:
        /// the entries, the rotated keys (partition in the low bits), and this 8's words 0, 3, 6.
        #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512ifma,avx512vbmi")]
        unsafe fn eight(&self, x: __m512i, p: [__m512i; 3], next: bool) -> (__m512i, __m512i, [__m512i; 3]) {
            let madd = |acc: __m512i, w: __m512i, i: usize| _mm512_madd52lo_epu64(acc, w, _mm512_set1_epi64(M52[i] as i64));
            let hi = |acc: __m512i, w: __m512i, i: usize| _mm512_madd52hi_epu64(acc, w, _mm512_set1_epi64(M52[i] as i64));
            let a = |i: usize| _mm512_set1_epi64(A52[i] as i64);
            let w = |i: usize| _mm512_permutexvar_epi8(self.idx[i], x);
            let (w0, w3, w6) = (w(0), w(1), w(2));
            let key = madd(madd(madd(a(0), w0, 0), w3, 1), hi(hi(_mm512_setzero_si512(), w0, 0), w3, 1), 8);
            let f10 = madd(madd(a(1), w6, 2), w(3), 3);
            let f20 = madd(madd(madd(madd(a(2), p[0], 4), p[1], 5), p[2], 6), w(4), 7);
            let rot = _mm512_rol_epi64::<{ 64 - (52 - PART_FIELD as i32) }>(key);
            let x10 = _mm512_srli_epi64::<{ 52 - FP_BITS[0] - FP_SHIFTS[0] }>(f10);
            let x20 = _mm512_srli_epi64::<{ 52 - FP_BITS[1] - FP_SHIFTS[1] }>(f20);
            let e = _mm512_ternarylogic_epi64::<0xca>(self.keep, rot, x10);
            let e = _mm512_ternarylogic_epi64::<0xca>(self.m10, e, x20);
            let e = if next { _mm512_ternarylogic_epi64::<0xca>(self.low, w(8), e) } else { _mm512_andnot_si512(self.low, e) };
            (e, rot, [w0, w3, w6])
        }

        #[target_feature(enable = "avx512f")]
        unsafe fn part(&self, lo: __m512i, hi: __m512i) -> __m512i {
            _mm512_and_si512(_mm512_permutex2var_epi32(lo, self.pidx, hi), self.pmask)
        }
    }

    /// Entries (with the next token if `next`) and partition fields of the
    /// `n ≤ STEP` contexts ending before t[j0..j0 + n]. Needs `j0 ≥ BACK`,
    /// `j0 + n ≤ t.len()` (`< ` without `next` allowed: `j0 + n - 1 ≤ len`),
    /// and outputs of `STEP`.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,avx512ifma,avx512vbmi")]
    pub unsafe fn hash_block(t: &[u16], j0: usize, n: usize, next: bool, e: &mut [u64], part: &mut [u32]) {
        assert!(j0 >= BACK && j0 + n <= t.len() + !next as usize && n <= STEP && e.len() >= STEP && part.len() >= STEP);
        let h = unsafe { Hasher::new() };
        let (ep, pp) = (e.as_mut_ptr(), part.as_mut_ptr());
        let mut p = unsafe { h.start(Hasher::load(t, j0)) };
        for r in (0..n).step_by(16) {
            let (lo, rlo, q) = unsafe { h.eight(Hasher::load(t, j0 + r), p, next) };
            let (hi, rhi, q) = unsafe { h.eight(Hasher::load(t, j0 + r + 8), q, next) };
            p = q;
            unsafe {
                _mm512_storeu_si512(ep.add(r).cast(), lo);
                _mm512_storeu_si512(ep.add(r + 8).cast(), hi);
                _mm512_storeu_si512(pp.add(r).cast(), h.part(rlo, rhi));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 33 }
        fn below(&mut self, n: u64) -> u64 { self.next() % n }
    }

    /// Streams of phrases from a small bank, with a few random tokens between:
    /// many repeated 6-, 10- and 20-grams that diverge after various lengths.
    fn corpus(seed: u64, streams: usize, len: usize, sep: Option<u16>) -> Vec<Vec<u16>> {
        // One phrase bank for every seed, so corpora and queries share it.
        let mut b = Lcg(42);
        let bank: Vec<Vec<u16>> = (0..60).map(|_| { let n = 4 + b.below(24) as usize; (0..n).map(|_| 1 + b.below(40) as u16).collect() }).collect();
        let mut g = Lcg(seed);
        (0..streams).map(|_| {
            let mut s = Vec::with_capacity(len);
            while s.len() < len {
                match g.below(10) {
                    0 => if let Some(b) = sep { s.push(b) },
                    1..=2 => s.push(1 + g.below(200) as u16),
                    _ => s.extend_from_slice(&bank[g.below(bank.len() as u64) as usize]),
                }
            }
            s.truncate(len);
            s
        }).collect()
    }

    fn seg_len(q: &[u16], r: usize, sep: Option<u16>) -> usize {
        let mut c = 0;
        while c < BACK && c <= r { c += 1; if Some(q[r + 1 - c]) == sep { break; } }
        c
    }

    /// Brute force over every corpus position: exact 6-gram, then depth by
    /// fingerprint (`fp`) or by exact tokens (`!fp`), as the documented semantics.
    fn brute(streams: &[Vec<u16>], q: &[u16], sep: Option<u16>, fp: bool) -> Vec<Option<(usize, BTreeMap<u32, u32>)>> {
        let mut by_key: HashMap<&[u16], Vec<(usize, usize)>> = HashMap::new();
        for (s, t) in streams.iter().enumerate() { for j in MIN..t.len() { by_key.entry(&t[j - MIN..j]).or_default().push((s, j)); } }
        let win = |t: &[u16], end: usize, lo: usize| -> Vec<u16> { (0..BACK).map(|k| if end >= lo + k + 1 { t[end - 1 - k] } else { STOP }).collect() };
        (0..q.len()).map(|r| {
            let c = seg_len(q, r, sep);
            if c < MIN { return None; }
            let levels = levels_within(c);
            let (eq, qw) = (hash_at(q, r + 1, r + 1 - c), win(q, r + 1, r + 1 - c));
            let found: Vec<(usize, u32)> = by_key.get(&q[r + 1 - MIN..r + 1])?.iter().map(|&(s, j)| {
                let t = &streams[s];
                let d = if fp {
                    let ec = hash_at(t, j, 0);
                    assert_eq!((check(ec.0), ec.1), (check(eq.0), eq.1), "equal keys hash apart");
                    agree(levels, ec.0 ^ eq.0)
                } else {
                    let cw = win(t, j, 0);
                    LEVELS[..levels].iter().take_while(|&&l| cw[..l] == qw[..l]).count()
                };
                (d, t[j] as u32)
            }).collect();
            let depth = found.iter().map(|f| f.0).max()?;
            let mut m = BTreeMap::new();
            for f in found.iter().filter(|f| f.0 == depth) { *m.entry(f.1).or_insert(0) += 1; }
            Some((depth, m))
        }).collect()
    }

    fn as_map(rows: &HintRows, i: usize) -> Option<(usize, BTreeMap<u32, u32>)> {
        rows.depth(i).map(|d| (d, rows.candidates(i).iter().map(|c| (c.token, c.count)).collect()))
    }

    fn small(slots: usize) -> SlotConfig { SlotConfig { part_bits: 4, bucket_bits: 8, slots: Some(slots), arena_bytes: 8 << 30 } }

    #[test]
    fn matches_brute_force() {
        const SEP: u16 = 999;
        let streams = corpus(1, 3, 4000, Some(SEP));
        let refs: Vec<&[u16]> = streams.iter().map(|s| s.as_slice()).collect();
        let q = corpus(2, 1, 3000, Some(SEP)).pop().unwrap();
        // Small arena: several passes, which must give the same table.
        let mut cfg = small(64);
        let one = SlotIndex::build(&refs, &cfg);
        cfg.arena_bytes = 4096;
        let idx = SlotIndex::build(&refs, &cfg);
        assert!(idx.stats().passes > 1 && one.stats().passes == 1);
        assert_eq!(idx.table, one.table);
        assert_eq!(idx.stats().dropped, 0, "the comparison needs no saturation");
        let rows = idx.query(&q, Some(SEP));
        let want = brute(&streams, &q, Some(SEP), true);
        let mut by_depth = [0usize; 3];
        for (r, w) in want.iter().enumerate() {
            assert_eq!(&as_map(&rows, r), w, "position {r}");
            if let Some((d, _)) = w { by_depth[*d] += 1; }
        }
        assert!(by_depth.iter().all(|&n| n > 50), "the corpus must exercise every depth: {by_depth:?}");
        // Pieces of the query agree with the whole.
        let piece = idx.query_range(&q, Some(SEP), 1234..2345);
        for r in 1234..2345 { assert_eq!(as_map(&piece, r - 1234), as_map(&rows, r)); }
    }

    #[test]
    fn fingerprints_overreach_at_their_rates() {
        // Per candidate with an equal 6-gram and 20 tokens of context: depth by
        // fingerprint is never below depth by tokens, and overreaches at about
        // 2^-12 (level 10) and 2^-6 (level 20, given level 10 agrees).
        let streams = corpus(3, 2, 6000, None);
        let q = corpus(4, 1, 5000, None).pop().unwrap();
        let mut by_key: HashMap<&[u16], Vec<(usize, usize)>> = HashMap::new();
        for (s, t) in streams.iter().enumerate() { for j in BACK..t.len() { by_key.entry(&t[j - MIN..j]).or_default().push((s, j)); } }
        let (mut n10, mut f10, mut n20, mut f20) = (0u64, 0u64, 0u64, 0u64);
        for r in BACK - 1..q.len() {
            let Some(list) = by_key.get(&q[r + 1 - MIN..r + 1]) else { continue };
            let eq = hash_at(&q, r + 1, 0).0;
            for &(s, j) in list {
                let t = &streams[s];
                let td = LEVELS.iter().take_while(|&&l| (1..=l).all(|k| t[j - k] == q[r + 1 - k])).count();
                let fd = agree(2, hash_at(t, j, 0).0 ^ eq);
                assert!(fd >= td, "a fingerprint missed an exact match");
                if td == 0 { n10 += 1; f10 += (fd > 0) as u64; }
                if td == 1 { n20 += 1; f20 += (fd > 1) as u64; }
            }
        }
        eprintln!("level 10: {f10} of {n10} overreach; level 20: {f20} of {n20}");
        assert!(n10 > 10_000 && n20 > 10_000, "too few samples: {n10} {n20}");
        assert!(f10 * 1000 < n10, "level 10: {f10} of {n10}");
        assert!(f20 * 20 < n20 && f20 > 0, "level 20: {f20} of {n20}");
    }

    #[test]
    fn hot_key_keeps_its_first_two_buckets_in_order() {
        // One 6-gram 40 times, each with its own next token and its own past.
        let mut g = Lcg(7);
        let mut s = Vec::new();
        for i in 0..40u16 {
            for _ in 0..25 { s.push(500 + g.below(1000) as u16); }
            s.extend_from_slice(&[1, 2, 3, 4, 5, 6, 100 + i]);
        }
        let cfg = SlotConfig { part_bits: 4, bucket_bits: 14, slots: Some(8), arena_bytes: 1 << 30 };
        let idx = SlotIndex::build(&[&s], &cfg);
        let (e, _) = hash_at(&[1, 2, 3, 4, 5, 6], 6, 0);
        let ch = check(e);
        assert_ne!(ch >> (KBITS - 14), ch.wrapping_mul(K0) >> 50, "the key's two buckets must differ for this test");
        let rows = idx.query(&[1, 2, 3, 4, 5, 6], None);
        let got: Vec<u32> = rows.candidates(5).iter().map(|c| c.token).collect();
        assert_eq!(got, (100..116).collect::<Vec<u32>>(), "survivors: the first 2 · slots in corpus order");
        assert_eq!(rows.total(5), 16);
        assert_eq!(idx.stats().dropped, 24);
        assert_eq!(rows.depth(5), Some(0));
        // count bin 6 (≥ 33? no: 16 → bin 4), purity 1/16 → bin 0
        assert_eq!(rows.cell(5), (7 + 4) * 6);
    }

    #[test]
    fn queries_stop_at_the_separator() {
        const SEP: u16 = 77;
        let pre: Vec<u16> = (200..215).collect();
        let doc: Vec<u16> = (1..=12).collect();
        let mut s = pre.clone();
        s.push(SEP);
        s.extend_from_slice(&doc);
        s.push(99);
        let idx = SlotIndex::build(&[&s], &small(16));
        let q = s[..s.len() - 1].to_vec();
        let end = q.len() - 1; // context: 15 pre tokens, SEP, 1..=12
        let seg = idx.query(&q, Some(SEP));
        let flat = idx.query(&q, None);
        // 13 tokens of segment: level 10 only, though 28 tokens match.
        assert_eq!(seg.depth(end), Some(1));
        assert_eq!(flat.depth(end), Some(2));
        assert_eq!(seg.candidates(end), &[Candidate { token: 99, count: 1 }]);
        // Context SEP, 1, 2, 3, 4 (5 tokens): no row, though the 6-gram
        // across the separator is in the corpus.
        let at = pre.len() + 4;
        assert_eq!(q[at], 4);
        assert_eq!(seg.depth(at), None);
        assert_eq!(flat.depth(at), Some(2));
        // Six tokens SEP..5: a 6-gram match, no deeper.
        assert_eq!(seg.depth(at + 1), Some(0));
    }

    #[test]
    fn simd_hash_equals_scalar() {
        if !simd_available() { eprintln!("no AVX-512 IFMA + VBMI: skipped"); return; }
        let mut g = Lcg(11);
        for len in [21usize, 37, 100, 5000, 4096 + 21 + 17] {
            let t: Vec<u16> = (0..len).map(|_| match g.below(4) { 0 => 0, 1 => 65534, _ => g.below(65535) as u16 }).collect();
            assert_eq!(SlotIndex::hash_selfcheck(&t), Some(true), "len {len}");
            // Without the next token, and at the very end of t.
            let (mut e, mut p) = (vec![0u64; avx512::STEP], vec![0u32; avx512::STEP]);
            let mut j0 = BACK;
            while j0 <= len {
                let n = avx512::STEP.min(len + 1 - j0);
                unsafe { avx512::hash_block(&t, j0, n, false, &mut e, &mut p) };
                for r in 0..n { assert_eq!((e[r], p[r]), hash_at(&t, j0 + r, 0), "len {len} at {}", j0 + r); }
                j0 += n;
            }
        }
        // The build is the same table either way.
        let streams = corpus(5, 2, 3000, None);
        let refs: Vec<&[u16]> = streams.iter().map(|s| s.as_slice()).collect();
        let (a, b) = (SlotIndex::build_with(&refs, &small(8), true), SlotIndex::build_with(&refs, &small(8), false));
        assert!(a.table == b.table && a.stats() == b.stats());
    }

    #[test]
    fn hash_is_pinned() {
        // Values of the scalar hash (equal to the reference's AVX-512 hash,
        // see simd_hash_equals_scalar), so hosts without AVX-512 check it too.
        let t: Vec<u16> = (0..24u16).map(|i| i * 2731 % 50257).collect();
        let got: Vec<(u64, u32)> = [6usize, 13, 20, 24].iter().map(|&j| hash_at(&t, j, 0)).collect();
        assert_eq!(got, PINNED);
        assert_eq!(M52[0] & 1, 1);
    }
    const PINNED: [(u64, u32); 4] = [(5862132567155408896, 9013), (11747556928954171392, 2259), (9492876201285648384, 9480), (1612864225670791168, 6644)];

    #[test]
    fn rows_and_cells() {
        let mut rows = HintRows::new();
        push_row(&mut [(0, 5), (1, 7), (1, 7), (1, 3), (0, 7)], &mut rows);
        assert_eq!(rows.candidates(0), &[Candidate { token: 3, count: 1 }, Candidate { token: 7, count: 2 }]);
        // depth 1, total 3 → count bin 2, purity 2/3 → bin 2
        assert_eq!(rows.cell(0), ((2 * 7) + 2) * 6 + 2);
        assert_eq!(rows.depth(0), Some(1));
        assert_eq!(rows.top(0), Some(Candidate { token: 7, count: 2 }));
        assert_eq!(CELLS, 168);
        assert_eq!(depth_of_cell(CELLS - 1), Some(2));
        assert_eq!(depth_of_cell(42), Some(0));
    }

    #[test]
    fn slots_follow_the_reference() {
        let c = SlotConfig::default();
        assert_eq!(c.slots_for(1000), 8);
        assert_eq!(c.slots_for(1_000_000_000), 8);
        assert_eq!(c.slots_for(4_000_000_000), 24);
        assert_eq!(c.slots_for(10_260_000_000), 48);
        assert_eq!(c.table_bytes(4_000_000_000), 48 << 30);
    }

    /// The stream index by brute force: every earlier-step occurrence,
    /// the last `cap`.
    fn stream_brute(steps: &[Vec<Vec<u32>>], sep: Option<u32>, cap: usize) -> Vec<Vec<Vec<Option<(usize, BTreeMap<u32, u32>)>>>> {
        let ctx_of = |run: &[u32], g: usize| { let mut c = 0; while c < BACK && c < g { c += 1; if Some(run[g - c]) == sep { break; } } c };
        let mut past: Vec<(usize, usize, usize)> = Vec::new(); // (step, run, g)
        let mut out = Vec::new();
        for (si, step) in steps.iter().enumerate() {
            let mut rs = Vec::new();
            for run in step {
                rs.push((1..=run.len()).map(|g| {
                    let reach = ctx_of(run, g);
                    if reach < MIN { return None; }
                    let occ: Vec<&(usize, usize, usize)> = past.iter().filter(|&&(s, r, c)| {
                        let o = &steps[s][r];
                        ctx_of(o, c) >= MIN && o[c - MIN..c] == run[g - MIN..g]
                    }).collect();
                    let found: Vec<(usize, u32)> = occ.iter().rev().take(cap).map(|&&(s, r, c)| {
                        let o = &steps[s][r];
                        let max = reach.min(ctx_of(o, c));
                        let n = (0..max).find(|&n| o[c - n - 1] != run[g - n - 1]).unwrap_or(max);
                        (levels_within(n), o[c])
                    }).collect();
                    let depth = found.iter().map(|f| f.0).max()?;
                    let mut m = BTreeMap::new();
                    for f in found.iter().filter(|f| f.0 == depth) { *m.entry(f.1).or_insert(0) += 1; }
                    Some((depth, m))
                }).collect());
            }
            for (ri, run) in step.iter().enumerate() { for g in 1..run.len() { past.push((si, ri, g)); } }
            out.push(rs);
        }
        out
    }

    #[test]
    fn stream_matches_brute_force() {
        const SEP: u32 = 999;
        let mut g = Lcg(9);
        let steps: Vec<Vec<Vec<u32>>> = (0..6).map(|si| (0..2).map(|ri| corpus(100 + si * 2 + ri, 1, 300 + g.below(200) as usize, Some(SEP as u16)).pop().unwrap().into_iter().map(u32::from).collect()).collect()).collect();
        for cap in [STREAM_CAP, 3] {
            let mut idx = StreamIndex::with_cap(Some(SEP), cap);
            let want = stream_brute(&steps, Some(SEP), cap);
            let mut hits = 0;
            for (si, step) in steps.iter().enumerate() {
                let runs: Vec<&[u32]> = step.iter().map(|r| r.as_slice()).collect();
                let got = idx.step(&runs);
                for (ri, rows) in got.iter().enumerate() {
                    for r in 0..rows.len() {
                        assert_eq!(as_map(rows, r), want[si][ri][r], "cap {cap} step {si} run {ri} row {r}");
                        hits += rows.depth(r).is_some() as usize;
                    }
                }
            }
            assert!(hits > 200, "too few matches to test: {hits}");
        }
    }

    #[test]
    fn stream_is_causal() {
        let a: Vec<u32> = (1..=8).collect();
        let mut run = a.clone();
        run.push(50);
        run.extend_from_slice(&a);
        run.push(60);
        let mut idx = StreamIndex::new(None);
        // The repeat inside step 0 sees nothing, its own step included.
        let r0 = idx.step(&[&run, &a]);
        assert!(r0[0].cells.iter().all(|&c| c == 0) && r0[1].cells.iter().all(|&c| c == 0));
        // Step 1 sees both of step 0's occurrences (the other run's too).
        let r1 = idx.step(&[&a]);
        let last = a.len() - 1;
        assert_eq!(r1[0].candidates(last), &[Candidate { token: 50, count: 1 }, Candidate { token: 60, count: 1 }]);
        assert_eq!(r1[0].depth(last), Some(0));
        // A run's own tail never feeds its rows: same rows whatever follows.
        let mut b = StreamIndex::new(None);
        b.step(&[&run, &a]);
        let mut longer = a.clone();
        longer.extend_from_slice(&[50, 1, 2, 3, 4, 5, 6, 7, 8]);
        let r1b = b.step(&[&longer]);
        for r in 0..a.len() { assert_eq!(as_map(&r1b[0], r), as_map(&r1[0], r)); }
    }
}
