#!/usr/bin/env python3
"""Research ledger: every pre-registered experiment's RESULT block in the
bench sources, as one JSON file for the obs research view.

    python3 scripts/research_ledger.py [out.json]

Reads the `//! RESULT ...` blocks of crates/*/src/bin/*.rs (the doc
comment each bench keeps its pre-registrations and results in), takes the
id, date, verdicts and headline from each, finds the commit that added it,
the PRE-REGISTERED block above it, and links it to the result before it in
the same file (the experiment it followed up). Programs (lines of
inquiry) group the files; tracks are the curated leaderboards in
benchmarks/research_tracks.json. No hand-written entries: what the bench
files say is what the ledger says.
"""

import glob
import json
import os
import re
import subprocess
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# lines of inquiry, by bench file stem prefix (first match wins)
PROGRAMS = [
    ("chain", "Two-hop memory: the CTM chase", ["c24_", "c25_", "c26_", "c27_", "c28_", "c29_", "c30_", "c31_", "e1_memory_answer"]),
    ("lm", "LM pretraining and n-gram hints", ["g1_", "h1_", "h2_", "h3_"]),
    ("recall", "Retrieval and recall", ["c16_", "c21_", "c23_", "r1_", "r2_", "r3_", "r4a_", "r4b_"]),
    ("rider", "Rider: a CTM steering a frozen LM", ["c0_", "c1_"]),
    ("probes", "Probes and lenses on LM states", ["j0", "j2_", "j3_", "l1_", "l3_", "p1_", "n1_", "w1_", "key_sweep"]),
    ("drift", "Drift and gating", ["d1_", "d3_", "d4_", "d5_", "d6_"]),
    ("notes", "Episodic notes, moments and the night", ["e", "night", "f1_", "b1_", "m1_", "m2_", "s1_", "t1_"]),
]

VERDICT_WORDS = {
    "YES": "yes", "PASSES": "yes", "HOLDS": "yes", "VALID": "yes",
    "NO": "no", "FAILS": "no", "NOT VALID": "no", "NOT TRUSTED": "no", "NOT READABLE": "no",
    "VOID": "void", "PARTIAL": "partial", "PARTLY": "partial", "WEAK": "partial",
}
CLAIM = re.compile(r"([A-Z][A-Z0-9'’ ,/+=\-]*?[A-Z0-9])(?::|,)?\s+(NOT VALID|NOT TRUSTED|NOT READABLE|YES|NO|VOID|PASSES|FAILS|HOLDS|PARTIAL|PARTLY|WEAK)\b")
BARE = re.compile(r"(?:^|[:.;]\s)(NOT VALID|NOT TRUSTED|NOT READABLE|VOID|PASSES|FAILS|HOLDS|PARTIAL|PARTLY|WEAK|VALID)\b")
HEAD = re.compile(r"^//! RESULT\s*([A-Z][A-Za-z]*[0-9][A-Za-z0-9]*)?(?:,? ([A-Z0-9][A-Z0-9]{0,9})(?=[\s(:]))?")
DATE = re.compile(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}")


def program_of(stem):
    for pid, _, prefixes in PROGRAMS:
        if any(stem.startswith(p) for p in prefixes):
            return pid
    return "other"


def doc_blocks(lines, start):
    """The `//!` lines of one block from `start`: until a blank `//!` line,
    the next RESULT / PRE-REGISTERED header, or the end of the doc comment."""
    out = []
    for i in range(start, len(lines)):
        ln = lines[i]
        if not ln.startswith("//!"):
            break
        body = ln[3:].lstrip(" ") if ln.startswith("//! ") else ln[3:]
        if i > start and (body.strip() == "" or ln.startswith("//! RESULT") or ln.startswith("//! PRE-REGISTERED")):
            break
        out.append(ln[4:] if ln.startswith("//! ") else ln[3:])
    return out


def header_text(block):
    """The block up to its first indented line: where the verdicts are."""
    head = []
    for ln in block:
        if head and ln.startswith("  "):
            break
        head.append(ln.strip())
    return " ".join(head)


def verdicts(head):
    found = [(re.sub(r"^(?:YES|NO),\s*", "", m.group(1).strip(" ,")), VERDICT_WORDS[m.group(2)]) for m in CLAIM.finditer(head)]
    if not found:
        found = [("", VERDICT_WORDS[m.group(1)]) for m in BARE.finditer(head)][:1]
    # drop claims that are only a seed list or a number
    return [(c, v) for c, v in found if c == "" or not re.fullmatch(r"[0-9 /,.+\-]*", c)]


def overall(vs):
    kinds = {v for _, v in vs}
    if not kinds:
        return "note"
    if len(kinds) == 1:
        return kinds.pop()
    if "void" in kinds:
        return "void"
    return "mixed"


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout


def added_in(path, needle):
    out = git("log", "--reverse", "--format=%h%x09%ad%x09%s", "--date=short", "-S", needle, "--", path)
    first = out.splitlines()[0] if out.strip() else ""
    if not first:
        return None
    h, d, s = first.split("\t", 2)
    return {"hash": h, "date": d, "subject": s}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "benchmarks", "research_ledger.json")
    files = sorted(glob.glob(os.path.join(ROOT, "crates", "*", "src", "bin", "*.rs")))
    entries = []
    for path in files:
        rel = os.path.relpath(path, ROOT)
        stem = os.path.splitext(os.path.basename(path))[0]
        lines = open(path, encoding="utf-8").read().splitlines()
        prereg = None  # the last PRE-REGISTERED block seen above
        prev = None
        n_in_file = 0
        for i, ln in enumerate(lines):
            if ln.startswith("//! PRE-REGISTERED"):
                prereg = {"line": i + 1, "text": "\n".join(doc_blocks(lines, i))}
            if not ln.startswith("//! RESULT"):
                continue
            block = doc_blocks(lines, i)
            m = HEAD.match(ln)
            n_in_file += 1
            eid = " ".join(g for g in (m.group(1), m.group(2)) if g) if m and m.group(1) else f"{stem}#{n_in_file}"
            k = 2
            while any(e["id"] == eid for e in entries) or any(e["id"] == f"{eid}" for e in entries):
                eid = f"{eid.split(' #')[0]} #{k}"
                k += 1
            head = header_text(block)
            dm = DATE.search(head)
            # verdicts come after the header's id and parenthesis, not from them
            tail = re.sub(r"^RESULT\s*[^:(]*(?:\([^)]*\))?:?\s*", "", head)
            vs = verdicts(tail)
            commit = added_in(rel, ln[4:60])
            e = {
                "id": eid,
                "file": rel,
                "line": i + 1,
                "program": program_of(stem),
                "date": dm.group(0) if dm else (commit["date"] if commit else None),
                "verdict": overall(vs),
                "claims": [{"claim": c, "verdict": v} for c, v in vs],
                "headline": head[:300],
                "text": "\n".join(block),
                "prereg": prereg if prereg and prereg["line"] < i + 1 else None,
                "parent": prev,
                "commit": commit,
            }
            entries.append(e)
            prev = eid
    tracks_path = os.path.join(ROOT, "benchmarks", "research_tracks.json")
    tracks = json.load(open(tracks_path)) if os.path.exists(tracks_path) else []
    ids = {e["id"] for e in entries}
    for t in tracks:
        for r in t["records"]:
            if r.get("entry") and r["entry"] not in ids:
                print(f"warning: track {t['id']} cites unknown entry {r['entry']}", file=sys.stderr)
    head = git("rev-parse", "--short", "HEAD").strip()
    doc = {
        "generated": date.today().isoformat(),
        "repo_head": head,
        "programs": [{"id": p, "title": t} for p, t, _ in PROGRAMS] + [{"id": "other", "title": "Other"}],
        "entries": entries,
        "tracks": tracks,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    by = {}
    for e in entries:
        by[e["verdict"]] = by.get(e["verdict"], 0) + 1
    print(f"{len(entries)} results from {len(files)} bench files, {len(tracks)} tracks → {out_path}; verdicts {by}")


if __name__ == "__main__":
    main()
