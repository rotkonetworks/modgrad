"""Run the JAX Sheaf model on the SAME mazes_{split}.json the Rust native engine
solves, using the SAME checkpoint, and report solve-rate + cell-accuracy. Also
dumps per-cell predicted grids so we can diff native vs JAX cell-by-cell and prove
the native pipeline (patchify -> forward -> reassemble) is correct, not just the
forward fixture. CPU only (JAX_PLATFORMS=cpu) to avoid the GPU/Xorg freeze."""
import json
import os
import pickle
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import jax.numpy as jnp

sys.path.insert(0, "/steam/rotko/sheaf-admm/src")
from omegaconf import OmegaConf
from sheaf_admm.models import ModelConfig
from sheaf_admm.training.loop import build_model, _forward
from sheaf_admm.training.tasks import MazeTask

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/steam/rotko/sheaf-admm/rolling_ckpt.pkl"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test"
K_EVAL = int(sys.argv[3]) if len(sys.argv) > 3 else 32
BENCH = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1"

d = pickle.load(open(CKPT, "rb"))
params = d["params"]
cfg = OmegaConf.create(d["config"])
mcfg = ModelConfig(**OmegaConf.to_container(cfg.model, resolve=True))
model = build_model(mcfg, "sheaf")

mz = json.load(open(f"{BENCH}/mazes_{SPLIT}.json"))
B, H, W = mz["batch"], mz["h"], mz["w"]
inputs = np.array(mz["tokens"], dtype=np.int32).reshape(B, H * W)
labels = np.array(mz["labels"], dtype=np.int32).reshape(B, H * W)

task = MazeTask()
fwd, targets, aux = task.prepare({"inputs": inputs, "labels": labels})
logits_window = _forward(model.apply, params, fwd, n_iter=K_EVAL, loss_window=1,
                         model_type="sheaf", training=False, rng=None)
logits_final = logits_window[-1]  # [N,B,out]
metrics = task.evaluate(logits_final, targets, aux)
print(f"[JAX {SPLIT} K={K_EVAL} epoch={d.get('epoch')}] "
      f"solved={metrics['solved']*100:.1f}%  cell_acc={metrics['cell_acc']*100:.2f}%")

# dump reassembled argmax grids for native cross-check
from sheaf_admm.data import views as V
recon = np.array(V.reassemble_logits(logits_final, aux["centers"], aux["image_hw"],
                                     task.num_classes, mode="mean"))
pred = recon.argmax(-1).reshape(B, H * W).astype(int)
out = f"{BENCH}/jax_pred_{SPLIT}.json"
json.dump({"split": SPLIT, "h": H, "w": W, "batch": B, "pred": pred.reshape(-1).tolist()},
          open(out, "w"))
print(f"wrote {out}")
