"""Convert a JAX training checkpoint (rolling_ckpt.pkl / checkpoint.pkl) into the
flat name->{shape,data} JSON that the Rust native engine consumes
(SheafWeights::from_flat). The Flax pytree is nested dicts under a top "params"
key; we flatten with '/' and drop the leading "params/" so keys match the
fixture (e.g. "MLPEncoderV2_0/dense/kernel", "rm/R_N", "rho_raw").

Usage:
  python export_ckpt.py [ckpt.pkl] [--ema] [-o out.json]
Defaults: /steam/rotko/sheaf-admm/rolling_ckpt.pkl -> sheaf_weights.json
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

DEF_CKPT = "/steam/rotko/sheaf-admm/rolling_ckpt.pkl"
DEF_OUT = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/sheaf_weights.json"


def flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(flatten(v, prefix + ("/" if prefix else "") + k))
    else:
        out[prefix] = np.asarray(tree)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=DEF_CKPT)
    ap.add_argument("--ema", action="store_true", help="export ema_params instead of params")
    ap.add_argument("-o", "--out", default=DEF_OUT)
    args = ap.parse_args()

    d = pickle.load(open(args.ckpt, "rb"))
    key = "ema_params" if args.ema else "params"
    tree = d[key]
    flat = flatten(tree)
    # drop the leading "params/" that Flax wraps everything in
    params = {}
    for k, v in flat.items():
        name = k[len("params/"):] if k.startswith("params/") else k
        params[name] = {"shape": list(v.shape), "data": v.reshape(-1).astype(float).tolist()}

    out = {"params": params}
    Path(args.out).write_text(json.dumps(out))
    n = sum(int(np.prod(v["shape"])) for v in params.values())
    print(f"wrote {args.out}: {len(params)} tensors, {n} scalars "
          f"(epoch={d.get('epoch')}, source={key})")


if __name__ == "__main__":
    main()
