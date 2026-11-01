//! Schema 2 neuron sketch: the binary, columnar per-checkpoint blob of
//! modgrad-obs (`docs/design/obs-neurons.md` §4.1 in the modgrad.com repo
//! is the byte-exact spec; `testdata/obsn-v2.bin` is the shared test vector,
//! byte-identical in both repos).
//!
//! Task-neutral: units, probe indices, positions and values. [`Sketch`]
//! mirrors the format one to one (f16 kept as raw bits, so a round trip is
//! exact); [`crate::inspect::Inspection::to_sketch`] fills one from a
//! collector run. [`Sketch::decode`] checks every length against the blob
//! before allocating, and rejects anything the encoder would not produce.

use std::fmt;

pub const MAGIC: [u8; 4] = *b"OBSN";
pub const SCHEMA: u32 = 2;
pub const HEADER_BYTES: usize = 88;
/// Empty exemplar or reader slot.
pub const EMPTY: u32 = u32::MAX;

pub const FLAG_SAMPLED: u32 = 1;
pub const FLAG_READERS: u32 = 2;
pub const FLAG_REGIMES: u32 = 4;
const FLAGS_KNOWN: u32 = FLAG_SAMPLED | FLAG_READERS | FLAG_REGIMES;

/// Caps (§4.1 and the 256 MiB upload cap of §5).
pub const MAX_BLOB: usize = 256 << 20;
pub const MAX_LAYERS: u32 = 4096;
pub const MAX_SINKS: u32 = 4096;
pub const MAX_NAME: usize = 64;
pub const MAX_K: u32 = 1024;
pub const MAX_BINS: u32 = 4096;
pub const MAX_R: u32 = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SketchError {
    /// The blob is shorter or longer than its header and tables say.
    Length { need: usize, have: usize },
    Magic,
    Schema(u32),
    /// A count over a cap, an unknown flag, non-zero padding, a bad name.
    Invalid(&'static str),
    /// The writer was given data that does not fit the format.
    Encode(String),
}

impl fmt::Display for SketchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length { need, have } => write!(f, "sketch: length {have}, layout needs {need}"),
            Self::Magic => write!(f, "sketch: not an OBSN blob"),
            Self::Schema(s) => write!(f, "sketch: schema {s}, expected {SCHEMA}"),
            Self::Invalid(s) => write!(f, "sketch: invalid: {s}"),
            Self::Encode(s) => write!(f, "sketch: encode: {s}"),
        }
    }
}
impl std::error::Error for SketchError {}

#[derive(Debug, Clone, PartialEq)]
pub struct SketchSink {
    pub name: String,
    pub coord: u32,
    pub width: u32,
    pub share: f32,
}

/// One layer's columns; `n = n_units()` rows (see §4.1 for each).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SketchLayer {
    pub name: String,
    pub total_units: u32,
    /// `Some` iff the sketch is sampled.
    pub unit_idx: Option<Vec<u32>>,
    pub pos_idx: Vec<u32>,
    pub pos_val: Vec<u16>,
    pub neg_idx: Vec<u32>,
    pub neg_val: Vec<u16>,
    pub hist_lo: Vec<f32>,
    pub hist_hi: Vec<f32>,
    pub hist: Vec<u32>,
    /// `[n x 4]`: mean, mean square, sink share, dead fraction.
    pub stats: Vec<f32>,
    pub r_partner: Vec<u32>,
    pub r_weight: Vec<u16>,
    pub regimes: Vec<u32>,
}

impl SketchLayer {
    pub fn n_units(&self) -> usize { self.hist_lo.len() }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sketch {
    pub step: u64,
    pub n_inputs: u64,
    pub k: u32,
    pub bins: u32,
    pub r: u32,
    pub index_bits: u32,
    pub has_regimes: bool,
    pub probe_hash: [u8; 32],
    pub layers: Vec<SketchLayer>,
    pub sinks: Vec<SketchSink>,
}

/// `v` as f16 bits, round to nearest even; finite values beyond the f16
/// range saturate to +-65504 (an activation is never infinite here).
pub fn f16_bits(v: f32) -> u16 {
    let h = half::f16::from_f32(v);
    if h.is_infinite() && v.is_finite() { if v > 0.0 { half::f16::MAX.to_bits() } else { half::f16::MIN.to_bits() } } else { h.to_bits() }
}
pub fn f16_value(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }

/// Exemplar pointer: `probe_index | position << index_bits`.
pub fn pack_idx(probe_index: u64, position: u64, index_bits: u32) -> Option<u32> {
    if !(1..=32).contains(&index_bits) { return None; }
    let lim = 1u64 << index_bits;
    if probe_index >= lim || (index_bits == 32 && position != 0) { return None; }
    let pos_lim = if index_bits == 32 { 1 } else { 1u64 << (32 - index_bits) };
    if position >= pos_lim { return None; }
    let v = probe_index | (position << index_bits);
    (v != EMPTY as u64).then_some(v as u32)
}
pub fn unpack_idx(idx: u32, index_bits: u32) -> Option<(u32, u32)> {
    if idx == EMPTY { return None; }
    if index_bits >= 32 { return Some((idx, 0)); }
    Some((idx & ((1u32 << index_bits) - 1), idx >> index_bits))
}

const fn pad4(n: usize) -> usize { (n + 3) & !3 }

/// Byte sizes of one layer's columns, in order (§4.1), or None on overflow.
fn layer_columns(n: usize, k: usize, bins: usize, r: usize, sampled: bool, regimes: bool) -> Option<[usize; 13]> {
    let nk = n.checked_mul(k)?;
    let nr = n.checked_mul(r)?;
    Some([
        if sampled { n.checked_mul(4)? } else { 0 },
        nk.checked_mul(4)?,
        pad4(nk.checked_mul(2)?),
        nk.checked_mul(4)?,
        pad4(nk.checked_mul(2)?),
        n.checked_mul(4)?,
        n.checked_mul(4)?,
        n.checked_mul(bins)?.checked_mul(4)?,
        n.checked_mul(16)?,
        nr.checked_mul(4)?,
        pad4(nr.checked_mul(2)?),
        if regimes { n.checked_mul(16)? } else { 0 },
        0,
    ])
}

struct W(Vec<u8>);
impl W {
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn u32s(&mut self, v: &[u32]) { for &x in v { self.u32(x); } }
    fn f32s(&mut self, v: &[f32]) { for &x in v { self.0.extend_from_slice(&x.to_le_bytes()); } }
    fn u16s(&mut self, v: &[u16]) { for &x in v { self.0.extend_from_slice(&x.to_le_bytes()); } self.pad(); }
    fn name(&mut self, s: &str) { self.0.extend_from_slice(s.as_bytes()); self.pad(); }
    fn pad(&mut self) { while self.0.len() % 4 != 0 { self.0.push(0); } }
}

fn check_name(s: &str) -> Result<(), SketchError> {
    if s.is_empty() || s.len() > MAX_NAME { return Err(SketchError::Encode(format!("name {s:?}: 1..={MAX_NAME} bytes"))); }
    Ok(())
}

impl Sketch {
    pub fn sampled(&self) -> bool { self.layers.first().is_some_and(|l| l.unit_idx.is_some()) }

    pub fn flags(&self) -> u32 {
        (if self.sampled() { FLAG_SAMPLED } else { 0 }) | (if self.r > 0 { FLAG_READERS } else { 0 }) | (if self.has_regimes { FLAG_REGIMES } else { 0 })
    }

    /// Bytes [`Sketch::encode`] produces.
    pub fn encoded_len(&self) -> Option<usize> {
        let (k, bins, r) = (self.k as usize, self.bins as usize, self.r as usize);
        let mut n = HEADER_BYTES;
        for l in &self.layers { n = n.checked_add(12 + pad4(l.name.len()))?; }
        for s in &self.sinks { n = n.checked_add(16 + pad4(s.name.len()))?; }
        for l in &self.layers {
            n = n.checked_add(layer_columns(l.n_units(), k, bins, r, self.sampled(), self.has_regimes)?.iter().sum())?;
        }
        Some(n)
    }

    pub fn encode(&self) -> Result<Vec<u8>, SketchError> {
        let e = |s: &str| SketchError::Encode(s.to_string());
        if self.k > MAX_K || self.bins > MAX_BINS || self.r > MAX_R { return Err(e("k, bins or r over its cap")); }
        if !(1..=32).contains(&self.index_bits) { return Err(e("index_bits must be 1..=32")); }
        if self.layers.len() > MAX_LAYERS as usize || self.sinks.len() > MAX_SINKS as usize { return Err(e("too many layers or sinks")); }
        let sampled = self.sampled();
        let (k, bins, r) = (self.k as usize, self.bins as usize, self.r as usize);
        for l in &self.layers {
            check_name(&l.name)?;
            let n = l.n_units();
            let ok = l.hist_hi.len() == n && l.pos_idx.len() == n * k && l.pos_val.len() == n * k && l.neg_idx.len() == n * k
                && l.neg_val.len() == n * k && l.hist.len() == n * bins && l.stats.len() == n * 4
                && l.r_partner.len() == n * r && l.r_weight.len() == n * r
                && l.regimes.len() == if self.has_regimes { n * 4 } else { 0 }
                && l.unit_idx.as_ref().map_or(!sampled, |u| sampled && u.len() == n)
                && (l.total_units as usize) >= n && (sampled || l.total_units as usize == n);
            if !ok { return Err(SketchError::Encode(format!("layer {:?}: column lengths disagree with n={n}, k={k}, bins={bins}, r={r}", l.name))); }
            if let Some(u) = &l.unit_idx {
                if !u.windows(2).all(|p| p[0] < p[1]) || u.last().is_some_and(|&x| x >= l.total_units) {
                    return Err(SketchError::Encode(format!("layer {:?}: unit_idx must ascend below total_units", l.name)));
                }
            }
        }
        for s in &self.sinks { check_name(&s.name)?; }
        let len = self.encoded_len().ok_or_else(|| e("size overflows"))?;
        if len > MAX_BLOB { return Err(SketchError::Encode(format!("{len} bytes over the {MAX_BLOB} cap; sample units"))); }
        let mut w = W(Vec::with_capacity(len));
        w.0.extend_from_slice(&MAGIC);
        w.u32(SCHEMA);
        w.0.extend_from_slice(&self.step.to_le_bytes());
        w.0.extend_from_slice(&self.n_inputs.to_le_bytes());
        for v in [self.flags(), self.layers.len() as u32, self.k, self.bins, self.r, self.index_bits, self.sinks.len() as u32, 0] { w.u32(v); }
        w.0.extend_from_slice(&self.probe_hash);
        for l in &self.layers { w.u32(l.name.len() as u32); w.u32(l.n_units() as u32); w.u32(l.total_units); w.name(&l.name); }
        for s in &self.sinks { w.u32(s.name.len() as u32); w.u32(s.coord); w.u32(s.width); w.f32s(&[s.share]); w.name(&s.name); }
        for l in &self.layers {
            if let Some(u) = &l.unit_idx { w.u32s(u); }
            w.u32s(&l.pos_idx); w.u16s(&l.pos_val);
            w.u32s(&l.neg_idx); w.u16s(&l.neg_val);
            w.f32s(&l.hist_lo); w.f32s(&l.hist_hi);
            w.u32s(&l.hist); w.f32s(&l.stats);
            w.u32s(&l.r_partner); w.u16s(&l.r_weight);
            w.u32s(&l.regimes);
        }
        debug_assert_eq!(w.0.len(), len);
        Ok(w.0)
    }

    /// Parse a blob. Total: every count is checked against caps and the
    /// blob's length before any column is allocated; no panics on any input.
    pub fn decode(b: &[u8]) -> Result<Sketch, SketchError> {
        let mut c = R { b, at: 0 };
        if b.len() > MAX_BLOB { return Err(SketchError::Invalid("blob over 256 MiB")); }
        c.need(HEADER_BYTES)?;
        if c.bytes(4)? != MAGIC { return Err(SketchError::Magic); }
        let schema = c.u32()?;
        if schema != SCHEMA { return Err(SketchError::Schema(schema)); }
        let step = c.u64()?;
        let n_inputs = c.u64()?;
        let [flags, n_layers, k, bins, r, index_bits, n_sinks, reserved] = [c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?];
        let mut probe_hash = [0u8; 32];
        probe_hash.copy_from_slice(c.bytes(32)?);
        if flags & !FLAGS_KNOWN != 0 { return Err(SketchError::Invalid("unknown flag bits")); }
        if reserved != 0 { return Err(SketchError::Invalid("reserved header field")); }
        if n_layers > MAX_LAYERS || n_sinks > MAX_SINKS || k > MAX_K || bins > MAX_BINS || r > MAX_R { return Err(SketchError::Invalid("count over cap")); }
        if !(1..=32).contains(&index_bits) { return Err(SketchError::Invalid("index_bits")); }
        if (flags & FLAG_READERS != 0) != (r > 0) { return Err(SketchError::Invalid("has_readers disagrees with r")); }
        let (sampled, regimes) = (flags & FLAG_SAMPLED != 0, flags & FLAG_REGIMES != 0);
        // Tables: each entry is at least 12 / 16 bytes, so these lengths are
        // bounded by the blob before the Vecs are made.
        c.need(n_layers as usize * 12 + n_sinks as usize * 16)?;
        let mut heads = Vec::with_capacity(n_layers as usize);
        for _ in 0..n_layers {
            let (nl, n, total) = (c.u32()? as usize, c.u32()?, c.u32()?);
            let name = c.name(nl)?;
            if total < n || (!sampled && total != n) { return Err(SketchError::Invalid("total_units")); }
            heads.push((name, n as usize, total));
        }
        let mut sinks = Vec::with_capacity(n_sinks as usize);
        for _ in 0..n_sinks {
            let (nl, coord, width, share) = (c.u32()? as usize, c.u32()?, c.u32()?, c.f32()?);
            sinks.push(SketchSink { name: c.name(nl)?, coord, width, share });
        }
        let mut need = c.at;
        for (_, n, _) in &heads {
            let cols = layer_columns(*n, k as usize, bins as usize, r as usize, sampled, regimes).ok_or(SketchError::Invalid("size overflows"))?;
            need = cols.iter().try_fold(need, |a, &x| a.checked_add(x)).ok_or(SketchError::Invalid("size overflows"))?;
        }
        if need != b.len() { return Err(SketchError::Length { need, have: b.len() }); }
        let (k, bins, r) = (k as usize, bins as usize, r as usize);
        let mut layers = Vec::with_capacity(heads.len());
        for (name, n, total_units) in heads {
            layers.push(SketchLayer {
                name, total_units,
                unit_idx: if sampled { Some(c.u32s(n)?) } else { None },
                pos_idx: c.u32s(n * k)?, pos_val: c.u16s(n * k)?,
                neg_idx: c.u32s(n * k)?, neg_val: c.u16s(n * k)?,
                hist_lo: c.f32s(n)?, hist_hi: c.f32s(n)?,
                hist: c.u32s(n * bins)?, stats: c.f32s(n * 4)?,
                r_partner: c.u32s(n * r)?, r_weight: c.u16s(n * r)?,
                regimes: if regimes { c.u32s(n * 4)? } else { Vec::new() },
            });
            let l = layers.last().expect("pushed");
            if let Some(u) = &l.unit_idx {
                if !u.windows(2).all(|p| p[0] < p[1]) || u.last().is_some_and(|&x| x >= l.total_units) { return Err(SketchError::Invalid("unit_idx")); }
            }
        }
        debug_assert_eq!(c.at, b.len());
        Ok(Sketch { step, n_inputs, k: k as u32, bins: bins as u32, r: r as u32, index_bits, has_regimes: regimes, probe_hash, layers, sinks })
    }
}

/// Bounds-checked little-endian cursor.
struct R<'a> { b: &'a [u8], at: usize }
impl<'a> R<'a> {
    fn need(&self, n: usize) -> Result<(), SketchError> {
        match self.at.checked_add(n) { Some(e) if e <= self.b.len() => Ok(()), _ => Err(SketchError::Length { need: self.at.saturating_add(n), have: self.b.len() }) }
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], SketchError> { self.need(n)?; let s = &self.b[self.at..self.at + n]; self.at += n; Ok(s) }
    fn u32(&mut self) -> Result<u32, SketchError> { Ok(u32::from_le_bytes(self.bytes(4)?.try_into().expect("4"))) }
    fn u64(&mut self) -> Result<u64, SketchError> { Ok(u64::from_le_bytes(self.bytes(8)?.try_into().expect("8"))) }
    fn f32(&mut self) -> Result<f32, SketchError> { Ok(f32::from_bits(self.u32()?)) }
    fn pad(&mut self) -> Result<(), SketchError> {
        let p = pad4(self.at) - self.at;
        if self.bytes(p)?.iter().any(|&x| x != 0) { return Err(SketchError::Invalid("non-zero padding")); }
        Ok(())
    }
    fn name(&mut self, n: usize) -> Result<String, SketchError> {
        if n == 0 || n > MAX_NAME { return Err(SketchError::Invalid("name length")); }
        let s = std::str::from_utf8(self.bytes(n)?).map_err(|_| SketchError::Invalid("name is not UTF-8"))?.to_string();
        self.pad()?;
        Ok(s)
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, SketchError> { Ok(self.bytes(n * 4)?.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().expect("4"))).collect()) }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, SketchError> { Ok(self.u32s(n)?.into_iter().map(f32::from_bits).collect()) }
    fn u16s(&mut self, n: usize) -> Result<Vec<u16>, SketchError> {
        let v = self.bytes(n * 2)?.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
        self.pad()?;
        Ok(v)
    }
}

/// The shared test vector (§4.1): both repos build or check exactly this.
/// Every value is spelled out so the other implementation's test can
/// assert the same ones.
pub fn test_vector() -> Sketch {
    let h = |v: f32| f16_bits(v);
    let mut hash = [0u8; 32];
    for (i, b) in hash.iter_mut().enumerate() { *b = i as u8 * 7 + 1; }
    Sketch {
        step: 1234567890123, n_inputs: 77, k: 2, bins: 3, r: 1, index_bits: 28, has_regimes: true, probe_hash: hash,
        layers: vec![
            SketchLayer {
                name: "a".into(), total_units: 10, unit_idx: Some(vec![1, 4, 9]),
                pos_idx: vec![5 | 3 << 28, 6 | 1 << 28, 7, EMPTY, 0, 1],
                pos_val: vec![h(1.5), h(-0.25), h(65504.0), 0, h(0.0), h(-0.0)],
                neg_idx: vec![8, 9, EMPTY, EMPTY, 2 | 15 << 28, 3],
                neg_val: vec![h(-2.0), h(-1.0), 0, 0, h(-65504.0), h(6.1035156e-5)],
                hist_lo: vec![-2.0, 0.0, -1e30], hist_hi: vec![1.5, 0.0, 1e30],
                hist: vec![1, 2, 3, 77, 0, 0, u32::MAX, 0, 1],
                stats: vec![0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 1.0, -1.0, 1e10, 0.5, 0.0],
                r_partner: vec![4, EMPTY, 0], r_weight: vec![h(0.5), 0, h(3.0)],
                regimes: vec![1, 2, 3, 4, 0, 0, 0, 77, 70, 0, 7, 0],
            },
            SketchLayer {
                name: "mlp.1".into(), total_units: 2, unit_idx: Some(vec![0, 1]),
                pos_idx: vec![10, 11, 12, 13],
                pos_val: vec![h(0.001), h(100.0), h(-3.0), h(2.0)],
                neg_idx: vec![EMPTY, EMPTY, 14, EMPTY],
                neg_val: vec![0, 0, h(-7.5), 0],
                hist_lo: vec![0.5, -3.0], hist_hi: vec![100.0, 2.0],
                hist: vec![0, 0, 77, 30, 30, 17],
                stats: vec![1.0, 2.0, 0.75, 0.0, -0.5, 4.0, 0.25, 0.125],
                r_partner: vec![1, 0], r_weight: vec![h(-1.0), h(0.0078125)],
                regimes: vec![0, 0, 0, 77, 77, 0, 0, 0],
            },
        ],
        sinks: vec![
            SketchSink { name: "z".into(), coord: 3, width: 10, share: 0.375 },
            SketchSink { name: "sync_out".into(), coord: 0, width: 4096, share: 0.0 },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTOR: &[u8] = include_bytes!("../testdata/obsn-v2.bin");

    #[test]
    fn test_vector_is_byte_exact() {
        let v = test_vector();
        let bytes = v.encode().unwrap();
        if std::env::var_os("OBSN_WRITE_VECTOR").is_some() {
            std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/obsn-v2.bin"), &bytes).unwrap();
        }
        assert_eq!(bytes, VECTOR, "writer drifted from the committed test vector");
        assert_eq!(bytes.len(), v.encoded_len().unwrap());
        assert_eq!(Sketch::decode(VECTOR).unwrap(), v);
        // Spot values the other repo's test also asserts.
        let d = Sketch::decode(VECTOR).unwrap();
        assert_eq!(unpack_idx(d.layers[0].pos_idx[0], 28), Some((5, 3)));
        assert_eq!(unpack_idx(d.layers[0].pos_idx[3], 28), None);
        assert_eq!(f16_value(d.layers[0].pos_val[1]), -0.25);
        assert_eq!(d.layers[0].pos_val[2], 0x7BFF);
        assert_eq!(d.layers[0].neg_val[5], 0x0400);
        assert_eq!(d.sinks[1].name, "sync_out");
    }

    #[test]
    fn round_trips_without_optional_columns() {
        let mut v = test_vector();
        v.r = 0;
        v.has_regimes = false;
        v.bins = 0;
        for l in &mut v.layers {
            l.unit_idx = None;
            l.total_units = l.n_units() as u32;
            l.r_partner.clear(); l.r_weight.clear(); l.regimes.clear(); l.hist.clear();
        }
        let b = v.encode().unwrap();
        assert_eq!(b.len(), v.encoded_len().unwrap());
        assert_eq!(Sketch::decode(&b).unwrap(), v);
        assert_eq!(v.flags(), 0);
    }

    #[test]
    fn decode_rejects_bad_blobs_without_panicking() {
        let good = VECTOR.to_vec();
        for p in 0..good.len() { assert!(Sketch::decode(&good[..p]).is_err(), "prefix {p}"); }
        let mut long = good.clone(); long.push(0);
        assert!(matches!(Sketch::decode(&long), Err(SketchError::Length { .. })));
        let patch = |off: usize, v: u32| { let mut b = good.clone(); b[off..off + 4].copy_from_slice(&v.to_le_bytes()); b };
        assert_eq!(Sketch::decode(&patch(0, u32::from_le_bytes(*b"OBSM"))), Err(SketchError::Magic));
        assert_eq!(Sketch::decode(&patch(4, 1)), Err(SketchError::Schema(1)));
        assert_eq!(Sketch::decode(&patch(4, 3)), Err(SketchError::Schema(3)));
        // Every header count at a huge value: an error, decided before allocation.
        for off in [24, 28, 32, 36, 40, 44, 48, 52] {
            for v in [u32::MAX, 1 << 20, 4097] { assert!(Sketch::decode(&patch(off, v)).is_err(), "off {off} = {v}"); }
        }
        // Layer table: n_units huge, total_units below n_units, name length huge.
        for (off, v) in [(88, u32::MAX), (92, u32::MAX), (92, 1 << 28), (96, 0), (88, 0)] {
            assert!(Sketch::decode(&patch(off, v)).is_err(), "table off {off} = {v}");
        }
        // Non-zero padding after the 1-byte name "a".
        let mut b = good.clone(); b[101] = 1;
        assert_eq!(Sketch::decode(&b), Err(SketchError::Invalid("non-zero padding")));
        // Random corruption: never a panic.
        let mut s = 0x1234_5678u64;
        for _ in 0..20000 {
            let mut b = good.clone();
            for _ in 0..3 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let at = (s >> 33) as usize % b.len();
                b[at] = (s >> 13) as u8;
            }
            let _ = Sketch::decode(&b);
        }
    }

    #[test]
    fn encode_refuses_what_decode_would_reject() {
        let mut v = test_vector();
        v.layers[0].pos_val.pop();
        assert!(v.encode().is_err());
        let mut v = test_vector();
        v.layers[1].name = String::new();
        assert!(v.encode().is_err());
        let mut v = test_vector();
        v.layers[0].unit_idx = Some(vec![4, 1, 9]);
        assert!(v.encode().is_err());
    }

    #[test]
    fn idx_packing() {
        assert_eq!(pack_idx(5, 3, 28), Some(5 | 3 << 28));
        assert_eq!(pack_idx(1 << 28, 0, 28), None);
        assert_eq!(pack_idx(0, 16, 28), None);
        assert_eq!(pack_idx(7, 0, 32), Some(7));
        assert_eq!(pack_idx(7, 1, 32), None);
        assert_eq!(pack_idx(u32::MAX as u64, 0, 32), None, "the empty marker is not a pointer");
        assert_eq!(unpack_idx(5 | 3 << 28, 28), Some((5, 3)));
        assert_eq!(f16_bits(1e9), 0x7BFF);
        assert_eq!(f16_bits(-1e9), 0xFBFF);
        assert_eq!(f16_value(f16_bits(1.5)), 1.5);
    }

    /// §4.2: bytes per unit at K=16, bins=32, R=4 with regimes, not sampled.
    #[test]
    fn size_per_unit_matches_the_doc() {
        let at = |n: usize, k: u32, bins: u32, r: u32, regimes: bool| {
            let (ku, bu, ru) = (k as usize, bins as usize, r as usize);
            let layer = SketchLayer {
                name: "l".into(), total_units: n as u32, unit_idx: None,
                pos_idx: vec![0; n * ku], pos_val: vec![0; n * ku], neg_idx: vec![0; n * ku], neg_val: vec![0; n * ku],
                hist_lo: vec![0.0; n], hist_hi: vec![0.0; n], hist: vec![0; n * bu], stats: vec![0.0; n * 4],
                r_partner: vec![0; n * ru], r_weight: vec![0; n * ru], regimes: vec![0; if regimes { n * 4 } else { 0 }],
            };
            let s = Sketch { step: 0, n_inputs: 1, k, bins, r, index_bits: 32, has_regimes: regimes, probe_hash: [0; 32], layers: vec![layer], sinks: vec![] };
            s.encode().unwrap().len()
        };
        let per = |k, bins, r, reg| (at(1000, k, bins, r, reg) - at(0, k, bins, r, reg)) as f64 / 1000.0;
        assert_eq!(per(16, 32, 4, true), 384.0);
        // Tier 1 (§4a): K=64, stats only; tier 2 adds bins=32, R=4, regimes.
        assert_eq!(per(64, 0, 0, false), 792.0);
        assert_eq!(per(64, 32, 4, true), 960.0);
    }
}
