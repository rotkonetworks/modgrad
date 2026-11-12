"""Per-position oracle for the additive head: best a(from)+b(to)+c(promo) fit to the teacher's policy
(minimum CE, convex), fitted separately on each position. An upper bound for any additive head."""
import json, sys, math, numpy as np
def fit(moves, p):
    fr = sorted({m[:2] for m in moves}); to = sorted({m[2:4] for m in moves}); pr = sorted({m[4:] for m in moves})
    X = np.zeros((len(moves), len(fr) + len(to) + len(pr)))
    for i, m in enumerate(moves):
        X[i, fr.index(m[:2])] = 1; X[i, len(fr) + to.index(m[2:4])] = 1; X[i, len(fr) + len(to) + pr.index(m[4:])] = 1
    p = np.array(p); w = np.zeros(X.shape[1])
    for _ in range(3000):
        z = X @ w; z -= z.max(); q = np.exp(z); q /= q.sum(); w -= 0.5 * (X.T @ (q - p))
    ce = -(p * np.log(q + 1e-12)).sum(); H = -(p[p > 0] * np.log(p[p > 0])).sum()
    return ce, H, int(q.argmax() == p.argmax()), float(p[q.argmax()])
rows = [json.loads(l) for l in open(sys.argv[1])]
if len(sys.argv) > 2: rows = rows[-int(sys.argv[2]):]
R = np.array([fit(r["moves"], r["p"]) for r in rows])
print(f"{sys.argv[1].split('/')[-1]} n={len(rows)} | oracle additive CE {R[:,0].mean():.3f} | teacher entropy {R[:,1].mean():.3f} | KL {(R[:,0]-R[:,1]).mean():.3f} | top-1 agree {100*R[:,2].mean():.1f}% | teacher p of its pick {R[:,3].mean():.3f}")
