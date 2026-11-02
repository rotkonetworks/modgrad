"""Dump Queen HCE-4 full-forward reference log-probs for the Rust parity check
of `modgrad_chess::queen` (queen-q0 step 3).

Our script, not release code. Their served model (`ChessFlamingoSmolLM3ForCausalLM`
in `models/vllm/flamingo.py`) is a vLLM `TransformersForCausalLM`, i.e. the HF
SmolLM3 modelling code inside vLLM, with the 16 `DenseXAttnInfer` bridge blocks
attached as forward PRE-hooks before decoder layers 0, 2, ..., 30. vLLM is CUDA-only
and not installed, so the reference here is assembled from the same two parts:

  * HF `transformers.SmolLM3ForCausalLM` (transformers 5.7, `attn_implementation=
    "eager"`), loaded from the release's `model.safetensors` (bf16) as float32
    (bf16 -> f32 is exact);
  * the release's own `DenseXAttnInfer`, UNMODIFIED, from a COPY of
    `models/vllm/flamingo.py` in a fresh scratch dir, vLLM stubbed exactly as in
    step 2 (`crates/modgrad-mouth/tests/fixtures/dense_xattn_parity.py`), built and
    loaded as `attach_xattn` does, from `xattn.safetensors` (never a .pt file);
  * hooks registered as `attach_xattn` does (`register_forward_pre_hook(...,
    with_kwargs=True)` on `layers[2i]`), with the body of their `_make_hook` for a
    single request: K/V from `layer.encode_kv(enc[i].unsqueeze(0))` (`fill_slot`),
    then `layer(y, K, V, segments=[(0, T)])` (the prefill path) on every forward.

Board states: the step-1 fixture `bt5_fixture.safetensors` `states`, which ARE the
release encoder's outputs (`Lc0Bt4HFModel` + `utils.encode_planes` capture) for
(fen, history) of `bt5_positions.json`, side-to-move order, i.e. `pov=True` as
`ChessFlamingoGenerator` uses.

Prompt: `apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
enable_thinking=False)` with the prompt from `inference_config.json`, exactly as
`ChessFlamingoGenerator._prompt_ids`, from copies of the tokenizer files. Both the
rendered string (tokenize=False) and the ids (tokenize=True) are dumped.

Per position: greedy-decode 16 tokens with the HF KV cache (hooks run on every
step), then ONE full no-cache forward over prompt + those 16 tokens; dump
log_softmax rows P-1 .. P+15 (P = prompt length): row 0 is the next-token
distribution at the last prompt position, rows 1..16 those at the 16 generated
positions (teacher-forced on the greedy tokens).

Run with the system python (torch) and `-I`; transformers comes from the given
site-packages dir (put first on sys.path):
  nice -n 19 python3 -I queen_forward_parity.py --release R --bt5-fixture D \
      --site-packages S --scratch NEW_EMPTY_DIR --out OUT

Output (in --out):
  queen_prompt.json       {prompt, rendered, ids, transformers, tokenizers, torch}
  queen_positions.json    [{index, tag, fen, history, greedy, greedy_full, eos_at, seconds}]
  queen_ref_logprobs.safetensors  logprobs [N, 17, vocab] f32
"""

import argparse
import json
import os
import shutil
import sys
import time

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
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"]
N_GEN = 16


def setup_scratch(scratch, release, site_packages):
    if os.path.exists(scratch) and os.listdir(scratch):
        sys.exit(f"scratch dir {scratch} must be new or empty")
    ref = os.path.join(scratch, "ref")
    deps = os.path.join(scratch, "deps")
    tok = os.path.join(scratch, "tok")
    os.makedirs(ref)
    os.makedirs(tok)
    mods = os.path.join(deps, "vllm", "model_executor", "models")
    os.makedirs(mods)
    shutil.copy(os.path.join(release, "models", "vllm", "flamingo.py"), os.path.join(ref, "queen_flamingo_ref.py"))
    for name in TOKENIZER_FILES:
        shutil.copy(os.path.join(release, name), os.path.join(tok, name))
    files = {
        os.path.join(deps, "vllm", "__init__.py"): STUB_VLLM,
        os.path.join(deps, "vllm", "model_executor", "__init__.py"): "",
        os.path.join(mods, "__init__.py"): "",
        os.path.join(mods, "transformers.py"): STUB_TFM,
    }
    for p, src in files.items():
        with open(p, "w") as f:
            f.write(src)
    # site-packages first (its tokenizers 0.22 is the one transformers 5.7 accepts),
    # then the stubs and the copied reference module ahead of everything.
    sys.path.insert(0, site_packages)
    sys.path.insert(0, deps)
    sys.path.insert(0, ref)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="queen_hce-4 release dir (read-only)")
    ap.add_argument("--bt5-fixture", required=True, help="step-1 dir with bt5_fixture.safetensors + bt5_positions.json")
    ap.add_argument("--site-packages", required=True, help="dir holding transformers (with SmolLM3) + tokenizers")
    ap.add_argument("--scratch", required=True, help="new empty dir for copies + stubs")
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=20, help="positions, evenly spaced over the step-1 set")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tok_dir = setup_scratch(a.scratch, a.release, a.site_packages)
    import torch
    import tokenizers
    import transformers
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, SmolLM3ForCausalLM
    torch.set_num_threads(a.threads)
    import queen_flamingo_ref as fl
    os.makedirs(a.out, exist_ok=True)

    # ---- prompt, as ChessFlamingoGenerator._prompt_ids
    with open(os.path.join(a.release, "inference_config.json")) as f:
        prompt = json.load(f)["prompt"]
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    msgs = [{"role": "user", "content": prompt}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    ids = [int(t) for t in out]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    print(f"prompt: {len(ids)} tokens, im_end={im_end}", flush=True)
    with open(os.path.join(a.out, "queen_prompt.json"), "w") as f:
        json.dump({"prompt": prompt, "rendered": rendered, "ids": ids, "im_end": im_end,
                   "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                   "torch": torch.__version__}, f, ensure_ascii=False, indent=1)

    # ---- positions + reference encoder states
    with open(os.path.join(a.bt5_fixture, "bt5_positions.json")) as f:
        positions = json.load(f)
    n_all = len(positions)
    idx = [round(i * (n_all - 1) / (a.n - 1)) for i in range(a.n)]
    with safe_open(os.path.join(a.bt5_fixture, "bt5_fixture.safetensors"), "pt") as f:
        sl = f.get_slice("states")
        states = torch.stack([sl[i:i + 1][0] for i in idx]).contiguous().float()
    assert states.shape == (len(idx), fl.N_XATTN, fl.N_ENC_SQUARES, 1024), states.shape

    # ---- decoder, f32
    t0 = time.time()
    model = SmolLM3ForCausalLM.from_pretrained(a.release, dtype=torch.float32, attn_implementation="eager",
                                               local_files_only=True, use_safetensors=True)
    model.eval()
    layers = model.model.layers
    assert len(layers) == 36, len(layers)
    assert model.lm_head.weight.dtype == torch.float32
    print(f"decoder loaded in {time.time() - t0:.1f}s; rope={model.config.rope_parameters} "
          f"no_rope_layers={model.config.no_rope_layers[:8]} attn={model.config._attn_implementation}", flush=True)

    # ---- bridge, as attach_xattn
    xl = torch.nn.ModuleList([fl.DenseXAttnInfer(1024, model.config.hidden_size) for _ in range(fl.N_XATTN)]).float().eval()
    sd = {}
    with safe_open(os.path.join(a.release, "xattn.safetensors"), "pt") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    missing, unexpected = xl.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:6], unexpected[:6])
    del sd
    positions_x = fl.xattn_positions(len(layers))
    assert positions_x == [2 * i for i in range(16)]

    cur = {"k": None, "v": None}

    def make_hook(xi):
        # Body of ChessFlamingoSmolLM3ForCausalLM._make_hook for one request.
        def hook(module, args, kwargs):
            if args:
                h, rest = args[0], args[1:]
            else:
                h, rest = kwargs["hidden_states"], ()
            squeeze = h.dim() == 3
            assert not squeeze or h.shape[0] == 1
            y = h[0] if squeeze else h
            y = xl[xi](y, cur["k"][xi], cur["v"][xi], [(0, y.shape[0])])
            y = y.unsqueeze(0) if squeeze else y
            if args:
                return (y, *rest), kwargs
            kwargs["hidden_states"] = y
            return args, kwargs
        return hook

    for xi, pos in enumerate(positions_x):
        layers[pos].register_forward_pre_hook(make_hook(xi), with_kwargs=True)

    P = len(ids)
    rows_lp, meta = [], []
    with torch.no_grad():
        for r, i in enumerate(idx):
            t1 = time.time()
            kv = [xl[xi].encode_kv(states[r, xi].unsqueeze(0)) for xi in range(fl.N_XATTN)]   # fill_slot
            cur["k"] = [k for k, _ in kv]
            cur["v"] = [v for _, v in kv]
            # greedy, HF KV cache
            o = model(input_ids=torch.tensor([ids]), use_cache=True)
            past, nxt = o.past_key_values, int(o.logits[0, -1].argmax())
            greedy = []
            for _ in range(N_GEN):
                greedy.append(nxt)
                o = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                past, nxt = o.past_key_values, int(o.logits[0, -1].argmax())
            del past, o
            t2 = time.time()
            # one full forward, teacher-forced on the greedy tokens
            full = ids + greedy
            logits = model(input_ids=torch.tensor([full]), use_cache=False).logits[0]
            lp = torch.log_softmax(logits[P - 1:P + N_GEN].float(), dim=-1)
            greedy_full = [int(t) for t in lp.argmax(-1)[:N_GEN]]
            rows_lp.append(lp.contiguous())
            eos = [k for k, t in enumerate(greedy) if t == im_end]
            p = positions[i]
            meta.append({"index": i, "tag": p["tag"], "fen": p["fen"], "history": p["history"],
                         "greedy": greedy, "greedy_full": greedy_full, "eos_at": eos,
                         "seconds_greedy": t2 - t1, "seconds_full": time.time() - t2})
            print(f"[{r + 1:2d}/{len(idx)}] pos {i:3d} {p['tag']:10s} greedy {t2 - t1:5.1f}s full {time.time() - t2:5.1f}s "
                  f"cache-vs-full argmax agree {sum(g == h for g, h in zip(greedy, greedy_full))}/{N_GEN} "
                  f"text {tok.decode(greedy)!r}", flush=True)

    save_file({"logprobs": torch.stack(rows_lp).contiguous()}, os.path.join(a.out, "queen_ref_logprobs.safetensors"))
    with open(os.path.join(a.out, "queen_positions.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
