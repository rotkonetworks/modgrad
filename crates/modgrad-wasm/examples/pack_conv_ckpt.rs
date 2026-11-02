//! Pack a `maze_spatial` checkpoint JSON into the binary the browser loads
//! (`conv_maze::pack_conv_ckpt`), and check it round-trips.
//!
//!   cargo run --release -p modgrad-wasm --example pack_conv_ckpt -- IN.ckpt.json OUT.bin

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (inp, out) = (a.get(1).expect("IN.ckpt.json"), a.get(2).expect("OUT.bin"));
    let json = std::fs::read_to_string(inp).unwrap();
    let bin = modgrad_wasm::conv_maze::pack_conv_ckpt(&json).unwrap();
    let a = modgrad_wasm::conv_maze::ConvMaze::from_ckpt_json(&json).unwrap();
    let b = modgrad_wasm::conv_maze::ConvMaze::from_bytes(&bin).unwrap();
    assert_eq!(a.store.data, b.store.data, "round trip changed the weights");
    std::fs::write(out, &bin).unwrap();
    eprintln!("{inp} ({} B) → {out} ({} B), {} params, {} trained at {:?} ticks", json.len(), bin.len(), b.store.len(), b.name, b.train_ticks);
}
