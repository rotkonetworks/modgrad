//! D1 encoder cache (docs/design/chess-distill.md, item 3): the BT5 encoder's
//! last-layer states, `[64 squares × hidden]` per position, for every line of
//! a jsonl with `fen` and `history` (FENs, oldest first).
//!
//!   bt5_cache --in teacher.jsonl --encoder ~/rotko/queen-work/hf/queen_hce-4/lc0
//!             --out DIR [--batch 16] [--limit N]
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
    std::fs::create_dir_all(&out).unwrap();

    let enc = Bt5Encoder::load_dir(&enc_dir).expect("encoder");
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&input).unwrap().lines().take(limit).map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("states.bf16")).unwrap());
    let t0 = std::time::Instant::now();
    let mut hidden = 0usize;
    for (ci, chunk) in rows.chunks(batch).enumerate() {
        let mut planes = Vec::new();
        for r in chunk {
            let hist: Vec<&str> = r["history"].as_array().into_iter().flatten().map(|h| h.as_str().unwrap()).collect();
            planes.extend(lc0_planes_fen(r["fen"].as_str().unwrap(), &hist).expect("planes"));
        }
        let states = enc.forward_last(&planes, chunk.len());
        hidden = states.len() / (chunk.len() * SQUARES);
        assert!(states.iter().all(|x| x.is_finite()), "non-finite BT5 state in chunk {ci}");
        let bytes: Vec<u8> = states.iter().flat_map(|&x| bf16(x).to_le_bytes()).collect();
        f.write_all(&bytes).unwrap();
        let done = (ci + 1) * batch;
        if ci % 25 == 0 { eprintln!("{}/{} positions, {:.3} s each", done.min(rows.len()), rows.len(), t0.elapsed().as_secs_f32() / done.min(rows.len()) as f32); }
    }
    f.flush().unwrap();
    let meta = serde_json::json!({"n": rows.len(), "squares": SQUARES, "hidden": hidden, "layer": "last", "dtype": "bf16-le",
        "source": input, "encoder": enc_dir, "square_order": "planes POV: index 0 = side-to-move a1"});
    std::fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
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
