"""Export a batch of REAL held-out test mazes (tokens + path labels) to JSON so the
Rust native engine can solve them and we can measure solve rate. 19x19, patch 3,
stride 2, 8-connectivity (matches the trained model)."""
import json, sys
import numpy as np

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
root = f"/steam/rotko/sheaf-admm/datasets/maze_std3_19px_2k/{SPLIT}"
inp = np.load(f"{root}/all__inputs.npy")  # [M, H*W] uint8, tokens 1-4
lab = np.load(f"{root}/all__labels.npy")  # [M, H*W] uint8, adds path=5
side = int(round(inp.shape[1] ** 0.5))
n = min(N, inp.shape[0])
out = {
    "split": SPLIT, "h": side, "w": side, "stride": 2, "connectivity": 8, "batch": n,
    "tokens": inp[:n].reshape(-1).astype(int).tolist(),
    "labels": lab[:n].reshape(-1).astype(int).tolist(),
}
p = f"/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/mazes_{SPLIT}.json"
json.dump(out, open(p, "w"))
print(f"wrote {p}: {n} mazes {side}x{side} (split={SPLIT})")
