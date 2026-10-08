"""Dump JAX autograd gradients of loss=sum(logits) w.r.t. selected params, on the
SAME fixture the Rust traced forward is validated against. Autograd-vs-autograd:
the Rust tape gradient must match these to f32 precision (no finite-diff, no kink
ambiguity). CPU-only so it never touches the display GPU.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "0"

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, str(Path("/steam/rotko/sheaf-admm/src")))
from sheaf_admm.models import SheafADMMModel, model_config_from_dict

FIX = "/steam/rotko/modgrad/crates/modgrad-sheaf/tests/fixtures/maze_forward.json"
CFG = "/steam/rotko/sheaf-admm/configs/experiment/maze_sheaf.yaml"

j = json.load(open(FIX))
K = int(os.environ.get("K_OVERRIDE", j["meta"]["K"]))

def arr(d):
    return np.asarray(d["data"], dtype=np.float32).reshape(d["shape"])

# rebuild the Flax param pytree from "/"-joined names
flat = {k: arr(v) for k, v in j["params"].items()}
params = {}
for name, val in flat.items():
    node = params
    parts = name.split("/")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = jnp.asarray(val)
params = {"params": params}

patches = jnp.asarray(arr(j["inputs"]["patches"]))
edges = jnp.asarray(np.asarray(j["inputs"]["edge_indices"]["data"], dtype=np.int32).reshape(j["inputs"]["edge_indices"]["shape"]))
npos = jnp.asarray(arr(j["inputs"]["node_positions"]))

cfg = model_config_from_dict(yaml.safe_load(open(CFG).read())["model"])
model = SheafADMMModel(config=cfg)

def forward_logits(p):
    logits_window, _, _ = model.apply(
        p, patches=patches, edge_indices=edges, node_positions=npos,
        num_iters=K, loss_window=1, training=False,
    )
    return logits_window  # [W=1, N, B, out]

def loss(p):
    return jnp.sum(forward_logits(p))

l = float(loss(params))
grads = jax.grad(loss)(params)
gp = grads["params"]
print(f"loss(sum logits) = {l:.5f}")

# dump the params the Rust test cross-checks (Flax kernel layout = Rust [in,out])
want = {
    "comm_dense.kernel": gp["MLPEncoderV2_0"]["comm_head"]["comm_dense"]["kernel"],
    "q_diag.kernel":     gp["MLPEncoderV2_0"]["objective_heads"]["q_diag_dense"]["kernel"],
    "lora_a.kernel":     gp["MLPEncoderV2_0"]["lora_A_dense"]["kernel"],
    "output_dense.kernel": gp["ConcatMLPDecoderV2_0"]["output_dense"]["kernel"],
    "rm_R_N":            gp["rm"]["R_N"],
    "rm_R_NW":           gp["rm"]["R_NW"],
}
out = {"loss": l, "K": K, "grads": {k: {"shape": list(v.shape), "data": np.asarray(v).ravel().tolist()} for k, v in want.items()}}
_suffix = os.environ.get("K_OVERRIDE")
outpath = f"/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/jax_grads{'_k'+_suffix if _suffix else ''}.json"
json.dump(out, open(outpath, "w"))
print("wrote", outpath)
for k, v in want.items():
    a = np.asarray(v)
    print(f"  {k:22} shape={a.shape} |g|max={np.abs(a).max():.4e} mean={a.mean():+.4e}")
