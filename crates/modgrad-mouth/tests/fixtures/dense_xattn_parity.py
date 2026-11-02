"""Dump reference outputs of Queen HCE-4's 16 cross-attention bridge blocks for the
Rust parity test of `modgrad_transformer::dense_xattn` (queen-q0 step 2).

Our script, not release code. It runs the release's own inference block,
`DenseXAttnInfer` from `models/vllm/flamingo.py`, UNMODIFIED, from a COPY in a fresh
scratch dir. vLLM is not installed (and is CUDA-only), so a minimal stub of the two
names the module imports at top level is written into the scratch dir:
`vllm.ModelRegistry` (register_model is a no-op) and
`vllm.model_executor.models.transformers.TransformersForCausalLM` (a bare
nn.Module base). Neither is touched by `DenseXAttnInfer`. Run with `python3 -I`.

Weights come only from `xattn.safetensors` (never a .pt file). The 16 blocks are
built and loaded exactly as `attach_xattn` does (`DenseXAttnInfer(1024, 2048)`,
`nn.ModuleList`, load_state_dict with missing == unexpected == []), in f32 on CPU.

Inputs (saved into the fixture, so Rust reads byte-identical data):
  y       [R*T, 2048]  random decoder rows, N(0,1), torch seed --seed; R=8 positions, T=12
  states  [R, 16, 64, 1024]  real BT5 states (step-1 fixture), side-to-move order,
          positions --positions (default 8 evenly spaced of 200)
For each block i (fed state i, as fill_slot does with enc[xi]):
  K,V   = layer.encode_kv(states[:, i])
  out   = layer(y, K, V, segments=[(12r, 12)])        prefill path (per-request runs)
  out_d = layer(y, K[tok], V[tok], segments=None)    decode path (per-token gather)
  assert out == out_d (to 1e-5 rel); save out, plus the pre-gate branches
  W_O(attn) and ffn(norm_ffn(y)) captured with forward hooks on W_O and ffn.fc2.

Output (in --out): dense_xattn_fixture.safetensors
  y, states, positions (int64 [R]), black_to_move (int64 [R]),
  alpha_attn / alpha_ffn [16], out / attn_branch / ffn_branch [16, R*T, 2048].
"""

import argparse
import json
import os
import shutil
import sys

STUB_VLLM = '''
class ModelRegistry:
    @staticmethod
    def register_model(*args, **kwargs):
        pass
'''
STUB_TFM = '''
import torch.nn as nn
class TransformersForCausalLM(nn.Module):
    pass
'''


def setup_scratch(scratch, release):
    if os.path.exists(scratch) and os.listdir(scratch):
        sys.exit(f"scratch dir {scratch} must be new or empty")
    ref = os.path.join(scratch, "ref")
    deps = os.path.join(scratch, "deps")
    os.makedirs(ref)
    mods = os.path.join(deps, "vllm", "model_executor", "models")
    os.makedirs(mods)
    shutil.copy(os.path.join(release, "models", "vllm", "flamingo.py"), os.path.join(ref, "queen_flamingo_ref.py"))
    files = {
        os.path.join(deps, "vllm", "__init__.py"): STUB_VLLM,
        os.path.join(deps, "vllm", "model_executor", "__init__.py"): "",
        os.path.join(mods, "__init__.py"): "",
        os.path.join(mods, "transformers.py"): STUB_TFM,
    }
    for p, src in files.items():
        with open(p, "w") as f:
            f.write(src)
    sys.path.insert(0, deps)
    sys.path.insert(0, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="queen_hce-4 release dir (read-only)")
    ap.add_argument("--bt5-fixture", required=True, help="step-1 dir with bt5_fixture.safetensors + bt5_positions.json")
    ap.add_argument("--scratch", required=True, help="new empty dir for copies + stubs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", default="", help="comma-separated indices (default: 8 evenly spaced)")
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    setup_scratch(a.scratch, a.release)
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(a.threads)
    import queen_flamingo_ref as fl

    with open(os.path.join(a.bt5_fixture, "bt5_positions.json")) as f:
        positions = json.load(f)
    n_all = len(positions)
    idx = [int(s) for s in a.positions.split(",")] if a.positions else \
        [round(i * (n_all - 1) / 7) for i in range(8)]
    black = [int(positions[i]["fen"].split()[1] == "b") for i in idx]
    R, T = len(idx), a.rows

    with safe_open(os.path.join(a.bt5_fixture, "bt5_fixture.safetensors"), "pt") as f:
        sl = f.get_slice("states")
        states = torch.stack([sl[i:i + 1][0] for i in idx]).contiguous().float()
    assert states.shape == (R, fl.N_XATTN, fl.N_ENC_SQUARES, 1024), states.shape

    g = torch.Generator().manual_seed(a.seed)
    y = torch.randn(R * T, 2048, generator=g, dtype=torch.float32)
    segments = [(r * T, T) for r in range(R)]
    tok = torch.arange(R).repeat_interleave(T)

    layers = torch.nn.ModuleList([fl.DenseXAttnInfer(1024, 2048) for _ in range(fl.N_XATTN)]).float().eval()
    sd = {}
    with safe_open(os.path.join(a.release, "xattn.safetensors"), "pt") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    missing, unexpected = layers.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:6], unexpected[:6])
    del sd
    l0 = layers[0]
    print(f"n_heads={l0.n_heads} n_kv_heads={l0.n_kv_heads} head_dim={l0.head_dim} n_rep={l0.n_rep} "
          f"eps={l0.norm_y.eps},{l0.norm_x.eps},{l0.norm_ffn.eps} ffn={tuple(l0.ffn.fc1.weight.shape)}", flush=True)

    outs, attn_br, ffn_br, aa, af = [], [], [], [], []
    with torch.no_grad():
        for i, layer in enumerate(layers):
            cap = {}
            h1 = layer.W_O.register_forward_hook(lambda m, inp, o: cap.__setitem__("attn", o.clone()))
            h2 = layer.ffn.fc2.register_forward_hook(lambda m, inp, o: cap.__setitem__("ffn", o.clone()))
            k, v = layer.encode_kv(states[:, i])                       # (R, 64, 2048)
            out = layer(y.clone(), k, v, segments)
            br = (cap["attn"], cap["ffn"])
            out_d = layer(y.clone(), k[tok], v[tok], None)
            h1.remove(); h2.remove()
            rel = ((out - out_d).abs().max() / out.abs().max()).item()
            dref = out - y
            rel_dd = ((out_d - y) - dref).abs().max().item() / dref.abs().max().item()
            assert rel <= 1e-5 and rel_dd <= 1e-4, (i, rel, rel_dd)
            ta, tf = torch.tanh(layer.alpha_attn).item(), torch.tanh(layer.alpha_ffn).item()
            print(f"block {i:2d}: tanh(a_attn)={ta:+.4f} tanh(a_ffn)={tf:+.4f} "
                  f"max|out-y|={dref.abs().max().item():.4g} prefill-vs-decode rel={rel:.2e} (delta {rel_dd:.2e})",
                  flush=True)
            outs.append(out); attn_br.append(br[0]); ffn_br.append(br[1])
            aa.append(layer.alpha_attn.item()); af.append(layer.alpha_ffn.item())

    os.makedirs(a.out, exist_ok=True)
    save_file({
        "y": y.contiguous(),
        "states": states,
        "positions": torch.tensor(idx, dtype=torch.int64),
        "black_to_move": torch.tensor(black, dtype=torch.int64),
        "alpha_attn": torch.tensor(aa, dtype=torch.float32),
        "alpha_ffn": torch.tensor(af, dtype=torch.float32),
        "out": torch.stack(outs).contiguous(),
        "attn_branch": torch.stack(attn_br).contiguous(),
        "ffn_branch": torch.stack(ffn_br).contiguous(),
    }, os.path.join(a.out, "dense_xattn_fixture.safetensors"))
    print(f"positions {idx} black_to_move {black}")


if __name__ == "__main__":
    main()
