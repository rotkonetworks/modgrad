"""Time Sakana's JAX Sheaf-ADMM forward and forward+grad on the maze fixture (CPU,
jitted, post-warmup). Companion to the Rust timing test for a like-for-like compare.
"""
import os, sys, json, time
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "0"
from pathlib import Path
import numpy as np, yaml, jax, jax.numpy as jnp

sys.path.insert(0, "/steam/rotko/sheaf-admm/src")
from sheaf_admm.models import SheafADMMModel, model_config_from_dict

FIX = "/steam/rotko/modgrad/crates/modgrad-sheaf/tests/fixtures/maze_forward.json"
CFG = "/steam/rotko/sheaf-admm/configs/experiment/maze_sheaf.yaml"
j = json.load(open(FIX)); K = j["meta"]["K"]
def arr(d): return np.asarray(d["data"], np.float32).reshape(d["shape"])
flat = {k: arr(v) for k, v in j["params"].items()}
params = {}
for name, val in flat.items():
    node = params
    for p in name.split("/")[:-1]: node = node.setdefault(p, {})
    node[name.split("/")[-1]] = jnp.asarray(val)
params = {"params": params}
patches = jnp.asarray(arr(j["inputs"]["patches"]))
edges = jnp.asarray(np.asarray(j["inputs"]["edge_indices"]["data"], np.int32).reshape(j["inputs"]["edge_indices"]["shape"]))
npos = jnp.asarray(arr(j["inputs"]["node_positions"]))
cfg = model_config_from_dict(yaml.safe_load(open(CFG).read())["model"])
model = SheafADMMModel(config=cfg)

@jax.jit
def fwd(p):
    lw, _, _ = model.apply(p, patches=patches, edge_indices=edges, node_positions=npos, num_iters=K, loss_window=1, training=False)
    return jnp.sum(lw)

grad = jax.jit(jax.grad(fwd))

def bench(fn, n=50):
    r = fn(params); jax.block_until_ready(r)  # warmup + compile
    t = time.perf_counter()
    for _ in range(n):
        r = fn(params); jax.block_until_ready(r)
    return (time.perf_counter() - t) / n * 1e3  # ms

fwd_ms = bench(fwd)
grad_ms = bench(grad)
print(f"JAX CPU (K={K}, batch={j['meta']['batch']}, jitted):")
print(f"  forward        {fwd_ms:8.2f} ms")
print(f"  forward+grad   {grad_ms:8.2f} ms")
json.dump({"forward_ms": fwd_ms, "grad_ms": grad_ms, "K": K}, open("/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/jax_timing.json", "w"))
