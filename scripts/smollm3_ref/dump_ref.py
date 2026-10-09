"""Dump HF transformers fp32 CPU reference logits for SmolLM3-3B.
usage: python -I dump_ref.py <snapshot_dir> <out_dir>"""
import json, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

snap, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(12)
PROMPTS = [
    "The history of the Roman Empire spans more than a thousand years, beginning with the founding of the city of Rome and ending with the fall of Constantinople in 1453. During this long period, the empire underwent many transformations in its political structure, its religion, and its relationship with neighbouring peoples, from the Republic to the Principate and the Dominate.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number using an iterative loop.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\ndef is_prime(k):\n    if k < 2:\n        return False\n    for d in range(2, int(k ** 0.5) + 1):\n        if k % d == 0:\n            return False\n    return True\n",
    "In chess, the Sicilian Defence begins with the moves 1. e4 c5. It is the most popular response to White's first move 1. e4, and it is known for leading to sharp, asymmetrical positions. Black fights for the centre from the flank, and after 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 the Najdorf Variation arises, which has been played by many world champions.",
    "Photosynthesis is the process by which green plants, algae and some bacteria convert light energy into chemical energy. Using carbon dioxide from the air and water from the soil, chloroplasts produce glucose and release oxygen as a by-product. The light-dependent reactions take place in the thylakoid membranes, while the Calvin cycle runs in the stroma of the chloroplast.",
]
GEN_PROMPT = "The capital of France is"
tok = AutoTokenizer.from_pretrained(snap)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float32, attn_implementation="eager")
model.eval()
print("loaded", time.time() - t0, flush=True)
meta = {"prompts": [], "gen": {}}
with torch.no_grad():
    for i, p in enumerate(PROMPTS):
        ids = tok(p, return_tensors="pt").input_ids
        t0 = time.time()
        logits = model(ids).logits[0].float().numpy()
        print(f"prompt {i}: {ids.shape[1]} tokens, {time.time()-t0:.1f}s", flush=True)
        np.asarray(ids[0].numpy(), dtype=np.int64).tofile(f"{out}/ids_{i}.bin")
        logits.astype(np.float32).tofile(f"{out}/logits_{i}.bin")
        meta["prompts"].append({"text": p, "n": int(ids.shape[1]), "ids": ids[0].tolist()})
    ids = tok(GEN_PROMPT, return_tensors="pt").input_ids
    g = model.generate(ids, max_new_tokens=24, do_sample=False, attention_mask=torch.ones_like(ids))
    meta["gen"] = {"prompt": GEN_PROMPT, "prompt_ids": ids[0].tolist(), "new_ids": g[0, ids.shape[1]:].tolist(),
                   "text": tok.decode(g[0, ids.shape[1]:])}
    print("gen:", meta["gen"]["text"], flush=True)
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print("done")
