"""Dump reference per-layer BT5 encoder states for the Rust parity test (queen-q0 step 1).

Our script, not release code. It imports the Queen HCE-4 release's reference
(`lc0/hf_model.py`, `utils/lc0_planes.py`) from COPIES placed in a fresh scratch
directory, so nothing executes from inside the download folder. Run with
`python3 -I` (isolated: no cwd / user site on sys.path).

`transformers` is not installed, so a minimal stub of the three names the
reference imports (`PretrainedConfig`, `PreTrainedModel`, `ModelOutput`) is
written into the scratch dir. python-chess (pure Python) is copied in from a
local site-packages given with --chess-pkg.

Outputs (in --out):
  bt5_positions.json         [{tag, fen, history: [prior FENs], root_fen, plies}]
  bt5_fixture.safetensors    planes      [N,112,64] lc0_planes.encode_fen_batch(fen, history)
                             planes_plies[N,112,64] hf_model._encode_classical_112_planes(root, plies)
                             states      [N,16,64,1024] embedding output + 15 layer outputs,
                                         captured as Queen's utils.encode_planes does
                                         (wrapping _forward_encoder), POV square order.

Never loads a .pt file; weights come only from lc0/model.safetensors.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time

STUB_INIT = '''
class PretrainedConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    use_return_dict = True
    @classmethod
    def register_for_auto_class(cls, auto_class=None):
        pass
'''
STUB_MODELING = '''
import torch.nn as nn
class PreTrainedModel(nn.Module):
    def __init__(self, config, *args, **kwargs):
        super().__init__()
        self.config = config
    def post_init(self):
        pass
    @classmethod
    def register_for_auto_class(cls, auto_class=None):
        pass
'''
STUB_UTILS = '''
class ModelOutput:
    pass
'''


def setup_scratch(scratch, release, chess_pkg):
    if os.path.exists(scratch) and os.listdir(scratch):
        sys.exit(f"scratch dir {scratch} must be new or empty")
    ref = os.path.join(scratch, "ref")
    deps = os.path.join(scratch, "deps")
    os.makedirs(ref)
    os.makedirs(os.path.join(deps, "transformers"))
    shutil.copy(os.path.join(release, "lc0", "hf_model.py"), os.path.join(ref, "hf_model.py"))
    shutil.copy(os.path.join(release, "utils", "lc0_planes.py"), os.path.join(ref, "lc0_planes.py"))
    shutil.copytree(chess_pkg, os.path.join(deps, "chess"), ignore=shutil.ignore_patterns("__pycache__"))
    t = os.path.join(deps, "transformers")
    for name, src in [("__init__.py", STUB_INIT), ("modeling_utils.py", STUB_MODELING), ("utils.py", STUB_UTILS)]:
        with open(os.path.join(t, name), "w") as f:
            f.write(src)
    sys.path.insert(0, deps)
    sys.path.insert(0, ref)


def read_games(pgn_path, offset_from_end, max_games):
    import chess.pgn
    games = []
    with open(pgn_path, "rb") as fb:
        base = max(0, os.path.getsize(pgn_path) - offset_from_end)
        fb.seek(base)
        chunk = fb.read(1 << 20)
        start = base + chunk.index(b"\n[Event ") + 1
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        while len(games) < max_games:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            moves = [m.uci() for m in g.mainline_moves()]
            if len(moves) >= 20:
                games.append(moves)
    return games


def fens_along(root_fen, plies, ep_mode):
    import chess
    b = chess.Board(root_fen)
    out = [b.fen(en_passant=ep_mode)]
    for u in plies:
        b.push(chess.Move.from_uci(u))
        out.append(b.fen(en_passant=ep_mode))
    return out


def shuffle_pair(board):
    """Two reversible quiet piece moves (one per side) so a b a' b' returns to `board`."""
    import chess
    def quiet(b):
        return [m for m in b.legal_moves
                if not b.is_capture(m) and b.piece_type_at(m.from_square) in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
                and not b.is_castling(m)]
    for a in quiet(board):
        b1 = board.copy(stack=False); b1.push(a)
        for c in quiet(b1):
            b2 = b1.copy(stack=False); b2.push(c)
            ar = chess.Move(a.to_square, a.from_square)
            if ar not in b2.legal_moves:
                continue
            b3 = b2.copy(stack=False); b3.push(ar)
            cr = chess.Move(c.to_square, c.from_square)
            if cr not in b3.legal_moves:
                continue
            return [a.uci(), c.uci(), ar.uci(), cr.uci()]
    return None


def make_positions(games, n, seed):
    import chess
    rng = random.Random(seed)
    start = chess.STARTING_FEN
    pos = []
    gi = 0

    def next_game():
        nonlocal gi
        g = games[gi % len(games)]
        gi += 1
        return g

    def add(tag, game_prefix, hist_len, ep_mode="legal"):
        # The current position is after all of game_prefix; history = the
        # hist_len positions before it (or all, if hist_len is None).
        fens = fens_along(start, game_prefix, ep_mode)
        k = len(game_prefix) if hist_len is None else min(hist_len, len(game_prefix))
        root_idx = len(game_prefix) - k
        pos.append({
            "tag": tag,
            "fen": fens[-1],
            "history": fens[root_idx:-1],
            "root_fen": fens[root_idx],
            "plies": game_prefix[root_idx:],
        })

    counts = {"full7": 130, "opening": 20, "truncated": 25, "repetition": 15, "longhist": 10}
    scale = n / sum(counts.values())
    counts = {k: max(1, round(v * scale)) for k, v in counts.items()}
    counts["full7"] += n - sum(counts.values())

    for _ in range(counts["full7"]):
        g = next_game()
        p = rng.randint(12, min(80, len(g) - 1))
        add("full7", g[:p], 7)
    for i in range(counts["opening"]):
        g = next_game()
        p = i % 8  # plies 0..7, so history reaches the start position (break path)
        add("opening", g[:p], 7)
    for i in range(counts["truncated"]):
        # Prefer positions right after a double pawn push (exercises the en-passant
        # synthesis on the repeated oldest board); half use raw FEN ep squares.
        g = next_game()
        cands = []
        b = chess.Board()
        for j, u in enumerate(g[:80]):
            m = chess.Move.from_uci(u)
            dbl = b.piece_type_at(m.from_square) == chess.PAWN and abs(m.to_square - m.from_square) == 16
            b.push(m)
            if dbl and j + 1 >= 8:
                cands.append(j + 1)
        # The oldest supplied board (the root, k plies back) is the one repeated
        # into the missing slots, so put the double push right before the root.
        k = i % 7
        cands = [r for r in cands if r + k <= len(g)]
        r = rng.choice(cands) if cands else rng.randint(12, min(70, len(g) - k))
        add("truncated", g[:r + k], k, "fen" if i % 2 else "legal")
    made = 0
    while made < counts["repetition"]:
        g = next_game()
        p = rng.randint(12, min(60, len(g) - 1))
        b = chess.Board()
        for u in g[:p]:
            b.push_uci(u)
        sh = shuffle_pair(b)
        if sh is None:
            continue
        extra = sh + (sh if made % 3 == 0 else []) + (sh[:2] if made % 2 else [])
        add("repetition", g[:p] + extra, 12)
        made += 1
    for _ in range(counts["longhist"]):
        g = next_game()
        p = rng.randint(20, min(80, len(g) - 1))
        add("longhist", g[:p], None)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="queen_hce-4 release dir (read-only)")
    ap.add_argument("--chess-pkg", required=True, help="path to a python-chess package dir to copy")
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--scratch", required=True, help="new empty dir for copies + stubs")
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args()

    setup_scratch(a.scratch, a.release, a.chess_pkg)
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(a.threads)
    import hf_model
    import lc0_planes

    games = read_games(a.pgn, 4_000_000, 2000)
    positions = make_positions(games, a.n, a.seed)
    print(f"{len(positions)} positions from {len(games)} games", flush=True)

    planes = lc0_planes.encode_fen_batch([p["fen"] for p in positions], [p["history"] for p in positions])
    planes_plies = torch.stack([hf_model._encode_classical_112_planes(p["root_fen"], p["plies"]) for p in positions])

    with open(os.path.join(a.release, "lc0", "config.json")) as f:
        cfg = json.load(f)
    model = hf_model.Lc0Bt4HFModel(hf_model.Lc0Bt4HFConfig(**cfg))
    sd = load_file(os.path.join(a.release, "lc0", "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    model.eval()

    states = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(positions), a.batch):
            captured = []
            orig = model._forward_encoder

            def wrapped(x, layer):
                if not captured:
                    captured.append(x)
                out = orig(x, layer)
                captured.append(out)
                return out

            model._forward_encoder = wrapped
            try:
                model(input_planes=planes[i:i + a.batch], return_dict=True)
            finally:
                del model._forward_encoder
            states.append(torch.stack(captured, dim=1))
            print(f"  batch {i // a.batch}: {time.time() - t0:.1f}s", flush=True)
    states = torch.cat(states).contiguous()
    assert states.shape == (len(positions), 16, 64, 1024), states.shape
    assert torch.isfinite(states).all()

    os.makedirs(a.out, exist_ok=True)
    save_file({"planes": planes.contiguous(), "planes_plies": planes_plies.contiguous(), "states": states},
              os.path.join(a.out, "bt5_fixture.safetensors"))
    with open(os.path.join(a.out, "bt5_positions.json"), "w") as f:
        json.dump(positions, f)
    tags = {}
    for p in positions:
        tags[p["tag"]] = tags.get(p["tag"], 0) + 1
    print("tags", tags)
    print("planes vs planes_plies identical:", bool(torch.equal(planes, planes_plies)))
    print(f"reference forward: {time.time() - t0:.1f}s for {len(positions)} positions, {a.threads} threads")


if __name__ == "__main__":
    main()
