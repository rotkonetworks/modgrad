"""Is the K=8 unrolled-CG backward numerically stable in f32? Compute JAX
gradients of loss=sum(logits) in float32 AND float64 and report their relative
difference. If JAX-f32 vs JAX-f64 already disagree by several %, the backward is
intrinsically ill-conditioned in f32 (exploding unrolled-CG gradient) — and the
Rust f32 tape being ~that far from JAX-f32 is expected, not a bug.
"""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import json, sys
from pathlib import Path
import numpy as np, yaml

FIX = "/steam/rotko/modgrad/crates/modgrad-sheaf/tests/fixtures/maze_forward.json"
CFG = "/steam/rotko/sheaf-admm/configs/experiment/maze_sheaf.yaml"
sys.path.insert(0, "/steam/rotko/sheaf-admm/src")

j = json.load(open(FIX))
K = j["meta"]["K"]

def run(f64):
    os.environ["JAX_ENABLE_X64"] = "1" if f64 else "0"
    import importlib, jax
    importlib.reload(jax)
    import jax.numpy as jnp
    from sheaf_admm.models import SheafADMMModel, model_config_from_dict
    dt = np.float64 if f64 else np.float32
    def arr(d): return np.asarray(d["data"], dtype=dt).reshape(d["shape"])
    flat = {k: arr(v) for k, v in j["params"].items()}
    params = {}
    for name, val in flat.items():
        node = params
        for p in name.split("/")[:-1]:
            node = node.setdefault(p, {})
        node[name.split("/")[-1]] = jnp.asarray(val)
    params = {"params": params}
    patches = jnp.asarray(arr(j["inputs"]["patches"]))
    edges = jnp.asarray(np.asarray(j["inputs"]["edge_indices"]["data"], dtype=np.int32).reshape(j["inputs"]["edge_indices"]["shape"]))
    npos = jnp.asarray(arr(j["inputs"]["node_positions"]))
    cfg = model_config_from_dict(yaml.safe_load(open(CFG).read())["model"])
    model = SheafADMMModel(config=cfg)
    def loss(p):
        lw, _, _ = model.apply(p, patches=patches, edge_indices=edges, node_positions=npos, num_iters=K, loss_window=1, training=False)
        return jnp.sum(lw)
    g = jax.grad(loss)(params)["params"]
    pick = {
        "comm_dense": g["MLPEncoderV2_0"]["comm_head"]["comm_dense"]["kernel"],
        "q_diag":     g["MLPEncoderV2_0"]["objective_heads"]["q_diag_dense"]["kernel"],
        "rm_R_N":     g["rm"]["R_N"],
    }
    return {k: np.asarray(v, dtype=np.float64).ravel() for k, v in pick.items()}

# run f64 first, then f32 in a subprocess-like reload (JAX x64 must be set before import)
import subprocess
g32 = run(False)
# f64 needs a clean interpreter; do it via a nested python call
code = "import os;os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='1'\n" + Path(__file__).read_text().split("# run f64 first")[0] + "\nimport json,numpy as np\nout=run(True)\njson.dump({k:v.tolist() for k,v in out.items()}, open('/tmp/g64.json','w'))\n"
subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "JAX_ENABLE_X64": "1"})
g64 = {k: np.asarray(v) for k, v in json.load(open("/tmp/g64.json")).items()}

print(f"K={K}: JAX float32 vs float64 gradient agreement")
for k in g32:
    a, b = g32[k], g64[k]
    ma = np.abs(a - b).max()
    mr = (np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)).max()
    print(f"  {k:12} |Δ|max={ma:.3e}  relmax={mr:.3e}  (|g|max={np.abs(b).max():.3e})")
