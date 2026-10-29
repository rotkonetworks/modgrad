//! Token distributions → byte distributions, in one teacher pass.
//!
//! A token-level teacher gives `p(token | context)` once per token. A byte
//! student needs `p(byte | context, bytes so far)` at every byte of the
//! gold token. Marginalising the teacher's distribution over the byte
//! strings of its vocabulary gives that without further teacher passes
//! (Marathe, Pagnoni et al. 2026, "Breaking the Token Ceiling", §2):
//!
//! - **End-of-token** (`eot = true`, exact): every token's byte string is
//!   followed by an extra symbol [`EOT`], and the student's stream gets
//!   one after every token. Byte `k` of the gold token is distributed as
//!   the mass of tokens whose string starts with the gold prefix, split
//!   by their `k`-th symbol; a token that ends at `k` puts its mass on
//!   `EOT`. The product of the gold symbols' probabilities telescopes to
//!   the teacher's probability of the gold token, so nothing is lost.
//! - **Marginalize-it** (`eot = false`, approximate): the same without the
//!   extra symbol. Tokens that end inside the gold token's prefix drop
//!   out and the rest is renormalised. Byte 0 is still exact.
//!
//! Tokens with no byte string (special tokens) carry no mass; the
//! distributions renormalise over the rest.

use crate::backend::BoxErr;
use crate::tokenizer::HfTokenizer;

/// The end-of-token symbol: index 256, after the 256 byte values.
pub const EOT: usize = 256;

/// Number of symbols per distribution: 257 with [`EOT`], else 256.
pub fn n_symbols(eot: bool) -> usize { if eot { 257 } else { 256 } }

/// The byte string of every token id, flattened.
#[derive(Debug, Clone)]
pub struct TokenBytes {
    offsets: Vec<usize>,
    bytes: Vec<u8>,
}

impl TokenBytes {
    /// From one byte string per token id; an empty string marks a token
    /// with no bytes (special tokens).
    pub fn from_strings(strings: &[Vec<u8>]) -> Self {
        let mut offsets = Vec::with_capacity(strings.len() + 1);
        let mut bytes = Vec::new();
        offsets.push(0);
        for s in strings {
            bytes.extend_from_slice(s);
            offsets.push(bytes.len());
        }
        Self { offsets, bytes }
    }

    /// From a byte-level BPE tokenizer (GPT-2 / Llama-3 / SmolLM style),
    /// whose vocabulary spells bytes with the GPT-2 byte↔unicode map.
    /// Special added tokens get no bytes; other added tokens are their
    /// raw text. Errors if a vocabulary token uses a character outside the
    /// map (the tokenizer is not byte-level).
    pub fn from_byte_level(tok: &HfTokenizer) -> Result<Self, BoxErr> {
        let inner = tok.inner();
        let added = inner.get_added_tokens_decoder();
        let unmap = unicode_to_byte();
        let n = inner.get_vocab_size(true);
        let mut strings = Vec::with_capacity(n);
        for id in 0..n as u32 {
            if let Some(t) = added.get(&id) {
                strings.push(if t.special { Vec::new() } else { t.content.as_bytes().to_vec() });
                continue;
            }
            let Some(s) = inner.id_to_token(id) else { strings.push(Vec::new()); continue };
            let mut b = Vec::with_capacity(s.len());
            for c in s.chars() {
                let v = unmap(c).ok_or_else(|| {
                    format!("token {id} {s:?}: {c:?} is not in the byte-level alphabet")
                })?;
                b.push(v);
            }
            strings.push(b);
        }
        Ok(Self::from_strings(&strings))
    }

    pub fn vocab_size(&self) -> usize { self.offsets.len() - 1 }

    pub fn get(&self, id: usize) -> &[u8] { &self.bytes[self.offsets[id]..self.offsets[id + 1]] }
}

/// Byte distributions for one gold token, given the teacher's
/// distribution `probs` over the vocabulary at that position.
///
/// Writes one distribution of [`n_symbols`] entries per gold symbol into
/// `out` (cleared first): `gold.len()` rows, plus a final row for the
/// [`EOT`] that follows the token when `eot`. A row whose conditioning
/// prefix has no teacher mass is all zero.
pub fn byte_distributions(
    probs: &[f32],
    table: &TokenBytes,
    gold: &[u8],
    eot: bool,
    out: &mut Vec<f32>,
) {
    assert_eq!(probs.len(), table.vocab_size(), "byte_distributions: probs vs vocab size");
    assert!(!gold.is_empty(), "byte_distributions: empty gold token");
    let ns = n_symbols(eot);
    let rows = gold.len() + eot as usize;
    out.clear();
    out.resize(rows * ns, 0.0);

    // Tokens still consistent with the gold prefix, shrinking each step.
    let mut live: Vec<usize> = (0..probs.len())
        .filter(|&id| probs[id] > 0.0 && !table.get(id).is_empty())
        .collect();
    for k in 0..rows {
        let row = &mut out[k * ns..(k + 1) * ns];
        let mut total = 0.0f64;
        let mut acc = vec![0.0f64; ns];
        for &id in &live {
            let s = table.get(id);
            let sym = if k < s.len() { s[k] as usize } else if eot && k == s.len() { EOT } else { continue };
            acc[sym] += probs[id] as f64;
            total += probs[id] as f64;
        }
        if total > 0.0 {
            for (r, a) in row.iter_mut().zip(&acc) { *r = (a / total) as f32; }
        }
        if k == gold.len() { break; }
        let g = gold[k];
        // Keep tokens whose next symbol is the gold byte and that go on
        // past it (with EOT, a token ending here still has its EOT ahead).
        live.retain(|&id| {
            let s = table.get(id);
            k < s.len() && s[k] == g && (eot || s.len() > k + 1)
        });
    }
}

/// Inverse of GPT-2's `bytes_to_unicode`: printable Latin-1 bytes map to
/// themselves, the other 68 bytes to U+0100 onwards in byte order.
fn unicode_to_byte() -> impl Fn(char) -> Option<u8> {
    let mut map = [None; 512];
    let printable = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    let mut next = 0x100u32;
    for b in 0..256u32 {
        let c = if printable(b) { b } else { let c = next; next += 1; c };
        map[c as usize] = Some(b as u8);
    }
    move |c: char| map.get(c as usize).copied().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(words: &[&str]) -> TokenBytes {
        TokenBytes::from_strings(&words.iter().map(|w| w.as_bytes().to_vec()).collect::<Vec<_>>())
    }

    fn at(out: &[f32], row: usize, sym: usize, eot: bool) -> f32 { out[row * n_symbols(eot) + sym] }

    /// The paper's Figure 2 example, prefix "is" with gold token "isu".
    #[test]
    fn paper_example() {
        let t = table(&["isu", "isk", "is", "mo", "n"]);
        let p = [0.5, 0.125, 0.125, 0.15, 0.1];
        let mut out = Vec::new();

        byte_distributions(&p, &t, b"isu", true, &mut out);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(at(&out, 0, b'i' as usize, true), 0.75));
        assert!(close(at(&out, 0, b'm' as usize, true), 0.15));
        assert!(close(at(&out, 1, b's' as usize, true), 1.0));
        assert!(close(at(&out, 2, b'u' as usize, true), 0.5 / 0.75));
        assert!(close(at(&out, 2, b'k' as usize, true), 0.125 / 0.75));
        assert!(close(at(&out, 2, EOT, true), 0.125 / 0.75));
        assert!(close(at(&out, 3, EOT, true), 1.0));

        byte_distributions(&p, &t, b"isu", false, &mut out);
        assert_eq!(out.len(), 3 * 256);
        assert!(close(at(&out, 2, b'u' as usize, false), 0.8));
        assert!(close(at(&out, 2, b'k' as usize, false), 0.2));
    }

    /// With EOT the gold symbols' probabilities multiply back to the
    /// teacher's probability of the gold token, and every row sums to 1.
    #[test]
    fn eot_is_exact() {
        let mut s = 7u64;
        let mut rnd = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 33) as u32 };
        let mut words: Vec<Vec<u8>> = (0..300).map(|_| {
            let len = 1 + rnd() as usize % 4;
            (0..len).map(|_| b'a' + (rnd() % 3) as u8).collect()
        }).collect();
        words.push(Vec::new()); // a special token
        let t = TokenBytes::from_strings(&words);
        let raw: Vec<f32> = (0..words.len()).map(|_| (rnd() % 1000) as f32 + 1.0).collect();
        let byte_mass: f32 = raw.iter().zip(&words).filter(|(_, w)| !w.is_empty()).map(|(p, _)| p).sum();
        let p: Vec<f32> = raw.iter().map(|x| x / byte_mass).collect();
        let mut out = Vec::new();
        for gold_id in [0usize, 5, 17, 123] {
            let gold = words[gold_id].clone();
            byte_distributions(&p, &t, &gold, true, &mut out);
            let mut prod = 1.0f64;
            for (k, &b) in gold.iter().enumerate() { prod *= at(&out, k, b as usize, true) as f64; }
            prod *= at(&out, gold.len(), EOT, true) as f64;
            // Every token with the same byte string as gold_id shares the mass.
            let same: f64 = words.iter().zip(&p).filter(|(w, _)| **w == gold).map(|(_, &q)| q as f64).sum();
            assert!((prod - same).abs() < 1e-5 * same.max(1e-3), "gold {gold_id}: {prod} vs {same}");
            for r in 0..=gold.len() {
                let sum: f32 = out[r * 257..(r + 1) * 257].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "row {r} sums to {sum}");
            }
        }
    }

    /// A real byte-level tokenizer: concatenated token bytes reproduce the
    /// text's UTF-8 exactly. Set `MODGRAD_TOKENIZER_JSON` to run it.
    #[test]
    fn byte_level_table_roundtrips_real_tokenizer() {
        let Ok(path) = std::env::var("MODGRAD_TOKENIZER_JSON") else { return };
        let tok = HfTokenizer::from_file(&path).expect("load tokenizer");
        let t = TokenBytes::from_byte_level(&tok).expect("byte-level table");
        for text in ["Tiramisu is lovely.", "  spaces\n\tand tabs", "你好 Hello 🚀", "naïve café — ok"] {
            let ids = tok.encode(text).expect("encode");
            let joined: Vec<u8> = ids.iter().flat_map(|&id| t.get(id as usize).to_vec()).collect();
            assert_eq!(joined, text.as_bytes(), "{text:?}");
        }
    }

    #[test]
    fn byte_level_map_is_a_bijection() {
        let unmap = unicode_to_byte();
        let mut seen = [false; 256];
        for c in (0u32..0x200).filter_map(char::from_u32) {
            if let Some(b) = unmap(c) { assert!(!seen[b as usize]); seen[b as usize] = true; }
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(unmap('Ġ'), Some(b' '));
        assert_eq!(unmap('Ċ'), Some(b'\n'));
        assert_eq!(unmap('a'), Some(b'a'));
    }
}
