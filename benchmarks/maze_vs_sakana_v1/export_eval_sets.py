"""Export the paper's FULL fixed eval sets (1000 mazes each) from the Sakana
maze_std3_19px_10k build to JSON for the Rust harnesses (tokens 1-4 =
wall/empty/start/goal, labels add path=5). These are the Table-1 test,
OOD-2x (37x37) and OOD-4x (73x73) splits; the older mazes_test*.json files hold
only the first 64 mazes of the 2k build.

    python3 export_eval_sets.py            # writes eval10k_{test,ood_2x,ood_4x}.json
"""
import json
import numpy as np

ROOT = "/steam/rotko/sheaf-admm/datasets/maze_std3_19px_10k"
OUT = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1"
for split, name in [("test", "test"), ("test_ood_2x", "ood_2x"), ("test_ood_4x", "ood_4x")]:
    inp = np.load(f"{ROOT}/{split}/all__inputs.npy")
    lab = np.load(f"{ROOT}/{split}/all__labels.npy")
    side = int(round(inp.shape[1] ** 0.5))
    out = {
        "split": split, "h": side, "w": side, "stride": 2, "connectivity": 8, "batch": int(inp.shape[0]),
        "tokens": inp.reshape(-1).astype(int).tolist(),
        "labels": lab.reshape(-1).astype(int).tolist(),
    }
    p = f"{OUT}/eval10k_{name}.json"
    with open(p, "w") as f:
        json.dump(out, f)
    print(f"wrote {p}: {inp.shape[0]} mazes {side}x{side}")
