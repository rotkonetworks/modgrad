//! Pack a `maze_label_fraction` checkpoint JSON into the compact binary the
//! browser loads (`attn_maze::pack_attn_ckpt`), and check it round-trips.
//!
//!   cargo run --release -p modgrad-wasm --example pack_attn_ckpt -- IN.ckpt.json OUT.bin

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (inp, out) = (a.get(1).expect("IN.ckpt.json"), a.get(2).expect("OUT.bin"));
    let json = std::fs::read_to_string(inp).unwrap();
    let bin = modgrad_wasm::attn_maze::pack_attn_ckpt(&json).unwrap();
    let a = modgrad_wasm::attn_maze::AttnMaze::from_ckpt_json(&json).unwrap();
    let b = modgrad_wasm::attn_maze::AttnMaze::from_bytes(&bin).unwrap();
    assert_eq!(a.store.data, b.store.data, "round trip changed the weights");
    std::fs::write(out, &bin).unwrap();
    eprintln!("{inp} ({} B) → {out} ({} B), {} params, ticks {}, route_len {}", json.len(), bin.len(), b.store.len(), b.ticks, b.route_len);
}
