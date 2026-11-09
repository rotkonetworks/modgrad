//! D1 encoder cache (docs/design/chess-distill.md, item 3): the BT5 encoder's
//! last-layer states, `[64 squares × hidden]` per position, for every line of
//! a jsonl with `fen` and `history` (FENs, oldest first).
//!
//!   bt5_cache --in teacher.jsonl --encoder ~/rotko/queen-work/hf/queen_hce-4/lc0
//!             --out DIR [--batch 16] [--limit N] [--layers L1,L2,...]
//!
//! `--layers` caches the listed states (0 = embedding, `layers` = last) from one
//! encoder pass, each in its own `DIR/L{n}/`; without it, the last layer goes
//! to `DIR/` itself (unchanged from D1).
//!
//! Writes `DIR/states.bf16` (row-major, little-endian bf16, round-to-nearest-even)
//! and `DIR/meta.json` ({n, squares, hidden, layer, source, square_order}).
//! Row i is line i of `--in`. Square order is the planes' POV order: index 0 is
//! the side-to-move's a1 (ranks are mirrored when black is to move).

use std::io::Write;

use modgrad_chess::bt5::{Bt5Encoder, SQUARES};
use modgrad_chess::encode::lc0_planes_fen;

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() { return 0x7fc0; }
    let round = 0x7fff + ((b >> 16) & 1);
    ((b + round) >> 16) as u16
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let input = val("--in").expect("--in");
    let enc_dir = val("--encoder").expect("--encoder");
    let out = std::path::PathBuf::from(val("--out").expect("--out"));
    let batch: usize = val("--batch").map_or(16, |x| x.parse().unwrap());
    let limit: usize = val("--limit").map_or(usize::MAX, |x| x.parse().unwrap());
    let enc = Bt5Encoder::load_dir(&enc_dir).expect("encoder");
    let n_layers = enc.cfg.layers;
    let wanted: Vec<usize> = val("--layers").map_or(vec![n_layers], |x| x.split(',').map(|l| l.parse().unwrap()).collect());
    assert!(wanted.iter().all(|&l| l <= n_layers), "--layers must be in 0..={n_layers}");
    let dirs: Vec<std::path::PathBuf> = if val("--layers").is_none() { vec![out.clone()] } else { wanted.iter().map(|l| out.join(format!("L{l}"))).collect() };
    for d in &dirs { std::fs::create_dir_all(d).unwrap(); }
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&input).unwrap().lines().take(limit).map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut fs: Vec<_> = dirs.iter().map(|d| std::io::BufWriter::new(std::fs::File::create(d.join("states.bf16")).unwrap())).collect();
    let t0 = std::time::Instant::now();
    let mut hidden = 0usize;
    for (ci, chunk) in rows.chunks(batch).enumerate() {
        let mut planes = Vec::new();
        for r in chunk {
            let hist: Vec<&str> = r["history"].as_array().into_iter().flatten().map(|h| h.as_str().unwrap()).collect();
            planes.extend(lc0_planes_fen(r["fen"].as_str().unwrap(), &hist).expect("planes"));
        }
        enc.forward_with(&planes, chunk.len(), |state, x| {
            if let Some(j) = wanted.iter().position(|&l| l == state) {
                hidden = x.len() / (chunk.len() * SQUARES);
                assert!(x.iter().all(|v| v.is_finite()), "non-finite BT5 state {state} in chunk {ci}");
                let bytes: Vec<u8> = x.iter().flat_map(|&v| bf16(v).to_le_bytes()).collect();
                fs[j].write_all(&bytes).unwrap();
            }
        });
        let done = (ci + 1) * batch;
        if ci % 25 == 0 { eprintln!("{}/{} positions, {:.3} s each", done.min(rows.len()), rows.len(), t0.elapsed().as_secs_f32() / done.min(rows.len()) as f32); }
    }
    for ((f, d), &l) in fs.iter_mut().zip(&dirs).zip(&wanted) {
        f.flush().unwrap();
        let layer = if l == n_layers { serde_json::json!("last") } else { serde_json::json!(l) };
        let meta = serde_json::json!({"n": rows.len(), "squares": SQUARES, "hidden": hidden, "layer": layer, "dtype": "bf16-le",
            "source": input, "encoder": enc_dir, "square_order": "planes POV: index 0 = side-to-move a1"});
        std::fs::write(d.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    }
    eprintln!("{} positions in {:.1}s", rows.len(), t0.elapsed().as_secs_f32());
}

#[cfg(test)]
mod tests {
    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(super::bf16(1.0), 0x3f80);
        assert_eq!(super::bf16(-2.0), 0xc000);
        // 1 + 2^-8 is exactly halfway between bf16 1.0 and 1.0078125: ties to even (1.0).
        assert_eq!(super::bf16(1.0 + 1.0 / 256.0), 0x3f80);
        assert_eq!(super::bf16(1.0 + 3.0 / 256.0), 0x3f82);
    }
}
