"""J3c: can a linear read of a line's block-22 row predict what the line is
worth to the model? Ridge on the mean centred row, folds by episode, the
ridge strength picked by an inner split of each training fold.
  python3 probe.py dump.jsonl
"""
import json, sys
import numpy as np

L = [json.loads(x) for x in open(sys.argv[1])]
X = np.array([l["row"] for l in L], dtype=np.float64)
ep = np.array([l["episode"] for l in L])
pos, ln = np.array([l["pos"] for l in L]), np.array([l["len"] for l in L])
fut, ans, lab = np.array([l["fut"] for l in L]), np.array([l["ans"] for l in L]), np.array([l["label"] for l in L])

def auroc(s, y):  # y: 1 important, 0 trivial
    p, n = s[y == 1], s[y == 0]
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))

def resid(t):  # t with position and length regressed out
    A = np.c_[np.ones(len(t)), pos, ln]
    return t - A @ np.linalg.lstsq(A, t, rcond=None)[0]

def ridge(Xtr, ytr, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (ytr - ytr.mean()))
    return lambda Xt: ((Xt - mu) / sd) @ w + ytr.mean()

def cv_pred(y, folds=4):
    eps = np.unique(ep); rng = np.random.default_rng(0); rng.shuffle(eps)
    out = np.zeros(len(y))
    for k in range(folds):
        te = np.isin(ep, eps[k::folds]); tr = ~te
        tre = np.unique(ep[tr]); inner = np.isin(ep, tre[::4]) & tr; fit = tr & ~inner
        best = min([1.0, 10.0, 100.0, 1000.0, 10000.0], key=lambda lam: np.mean((ridge(X[fit], y[fit], lam)(X[inner]) - y[inner]) ** 2))
        out[te] = ridge(X[tr], y[tr], best)(X[te])
    return out

def thirds(t):
    lo, hi = np.quantile(t, [1 / 3, 2 / 3]); keep = (t <= lo) | (t >= hi)
    return keep, (t >= hi).astype(int)

print(f"J3c probe, {len(L)} lines, {len(np.unique(ep))} episodes")
for name, t in [("FUT beyond position and length", resid(fut)), ("ANS beyond position and length", resid(ans)), ("FUT raw", fut)]:
    keep, y = thirds(t)
    s = cv_pred(t)
    print(f"  {name}: probe AUROC {auroc(s[keep], y[keep]):.3f} (POS {auroc(pos[keep], y[keep]):.3f}, LEN {auroc(ln[keep], y[keep]):.3f}); r {np.corrcoef(s, t)[0, 1]:+.3f}")
m = lab != 3
s = cv_pred((lab >= 4).astype(float))
print(f"  labels 4-5 vs 1-2: probe AUROC {auroc(s[m], (lab[m] >= 4).astype(int)):.3f} (LEN {auroc(ln[m], (lab[m] >= 4).astype(int)):.3f})")
