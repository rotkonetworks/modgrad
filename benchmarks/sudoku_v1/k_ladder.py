"""K-ladder: eval a frozen Sheaf checkpoint at increasing ADMM iteration counts.

Does thinking longer (more ADMM sweeps than the K=50 used during the training
run's eval) lift the HARD tier — meaning its missing cells are iteration-limited
(chains the trained K couldn't finish) — or is it flat, meaning they're
representation-limited? Runs eval-only on the trained EMA params; no retrain.

    cd /steam/rotko/sheaf-admm && JAX_PLATFORMS=cpu uv run python \
        /steam/rotko/modgrad/benchmarks/sudoku_v1/k_ladder.py <ckpt.pkl>
"""

from __future__ import annotations

import pickle
import sys

import jax
import numpy as np
from omegaconf import OmegaConf

import sheaf_admm as _sheaf_admm  # noqa: F401  (sets matmul precision)
from sheaf_admm.data import PuzzleDataset
from sheaf_admm.models import model_config_from_dict
from sheaf_admm.training import build_model, create_train_state, evaluate, make_task


def val_batches(data_dir, split, batch_size):
    ds = PuzzleDataset(data_dir, split)
    for _set, batch in ds.iter_test_batches(batch_size):
        out = {"inputs": np.asarray(batch["inputs"]), "labels": np.asarray(batch["labels"])}
        for key in ("height", "width"):
            if key in batch:
                out[key] = batch[key]
        yield out


def main() -> None:
    ckpt_path = sys.argv[1]
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)
    cfg = OmegaConf.create(ckpt["config"])
    t = cfg.training
    bs = t.batch_size

    task = make_task(cfg.task, **OmegaConf.to_container(cfg.task_cfg, resolve=True))
    model_cfg = model_config_from_dict(OmegaConf.to_container(cfg.model, resolve=True))
    model = build_model(model_cfg, cfg.model_type)
    graph_readout = model_cfg.mpnn_graph_readout

    sample = next(val_batches(cfg.data.dir, cfg.data.val_splits[0], bs))
    sample_fwd, _, _ = task.prepare(sample)
    state = create_train_state(
        model, sample_fwd, model_type=cfg.model_type, lr=t.lr, weight_decay=t.weight_decay,
        warmup_steps=t.warmup_steps, grad_clip=t.grad_clip, ema_decay=t.ema_decay,
        k_init=t.K_train, loss_window=t.loss_window, seed=t.seed,
    )
    # Load the trained weights (eval uses EMA params).
    state = state.replace(params=ckpt["params"], ema_params=ckpt["ema_params"])

    ks = [10, 20, 50, 100, 200, 400]
    print(f"K-ladder on {ckpt_path}  (trained K={t.K_train}, run-eval K={t.K_eval})")
    print(f"{'split':<20} " + "  ".join(f"K={k:<4}" for k in ks))
    print("-" * 72)
    for split in cfg.data.val_splits:
        cells = []
        for k in ks:
            m = evaluate(state, task, val_batches(cfg.data.dir, split, bs),
                         model_type=cfg.model_type, graph_readout=graph_readout, k_eval=k)
            cells.append(f"{m.get('solved', 0.0) * 100:5.1f}%")
        print(f"{split:<20} " + "  ".join(f"{c:<6}" for c in cells))


if __name__ == "__main__":
    main()
