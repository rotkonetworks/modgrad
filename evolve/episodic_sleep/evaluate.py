#!/usr/bin/env python3
"""nanoevolve evaluator for BioSleepPolicy (episodic_sleep)."""
import hashlib, json, os, subprocess, sys

mode, worktree, scratch, out = sys.argv[1:5]


def report(**fields):
    with open(out, "w") as f:
        json.dump(fields, f)
    sys.exit(0)


def run(cmd):
    return subprocess.run(cmd, cwd=worktree, capture_output=True, text=True, timeout=240)


# Fast correctness gates
for cmd, label in [
    (["cargo", "test", "--release", "-p", "modgrad-memory", "--lib", "episode::tests"], "episode_tests"),
    (["cargo", "test", "--release", "-p", "modgrad-ctm", "--lib", "bio::sleep_policy::tests"], "sleep_policy_tests"),
]:
    r = run(cmd)
    if r.returncode != 0:
        report(ok=False, stage=label, score=0.0, feedback=(r.stdout + "\n" + r.stderr)[-2500:])

if mode == "check":
    report(ok=True, stage="check", score=0.0, feedback="episode::tests and bio::sleep_policy::tests passed")

if mode == "holdout":
    salt = os.environ.get("NE_SEED_SALT", "default-salt")
    h = int(hashlib.sha256(salt.encode()).hexdigest()[:8], 16) % 9000
    base = 1000 + h
    seeds = f"{base},{base+1},{base+2}"
else:
    seeds = "0,1,2"

r = run([
    "cargo", "run", "--release", "-p", "modgrad-lm-memory-bench",
    "--bin", "em4_evolve_bio_memory", "--",
    "--eval-policy", "--seeds", seeds,
])
if r.returncode != 0:
    report(ok=False, stage="bench", score=0.0, feedback=(r.stdout + "\n" + r.stderr)[-2500:])

payload = None
for line in r.stdout.splitlines():
    if line.startswith("EVAL_JSON:"):
        payload = json.loads(line[len("EVAL_JSON:"):])
        break

if payload is None:
    report(ok=False, stage="parse", score=0.0, feedback="missing EVAL_JSON line:\n" + r.stdout[-1500:])

# Hard zero-leak / non-degradation gates
if payload["cultural_waking"] < 0.90 or payload["cultural_swap"] < 0.90 or payload["base_retention"] < 0.85:
    report(
        ok=False,
        stage="gate",
        score=0.0,
        metrics=payload,
        feedback=(
            f"failed gate: waking={payload['cultural_waking']:.3f}, "
            f"swap={payload['cultural_swap']:.3f}, base={payload['base_retention']:.3f}"
        ),
    )

scenarios = {
    "base_retention": payload["base_retention"],
    "day1_retention": payload["day1_retention"],
    "all_novel_10d": payload["all_novel_10d"],
    "cultural_absorb": payload["cultural_absorb"],
}
feedback = (
    f"[{mode} seeds={seeds}] score={payload['score']:.4f} | "
    f"base={payload['base_retention']:.3f} day1={payload['day1_retention']:.3f} "
    f"all_novel={payload['all_novel_10d']:.3f} "
    f"cult_wake={payload['cultural_waking']:.3f} cult_swap={payload['cultural_swap']:.3f} "
    f"cult_absorb={payload['cultural_absorb']:.3f}"
)
report(ok=True, stage="done", score=payload["score"], scenarios=scenarios, metrics=payload, feedback=feedback)
