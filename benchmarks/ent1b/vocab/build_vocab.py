#!/usr/bin/env python3
"""ENT-1b vocabulary pipeline (docs/design/ent1b-wide-item-vocabulary.md, "The vocabulary").

  python3 -I benchmarks/ent1b/vocab/build_vocab.py --exclude-words EXCL.txt [--concurrency 4]
  python3 -I benchmarks/ent1b/vocab/build_vocab.py --dry-run --out-dir DIR --exclude-words EXCL.txt   (no model calls)

EXCL.txt comes from the Rust stream generator:  ent1b --dump-stream-words EXCL.txt

Stages: writers (Sonnet, one `claude -p` call per category, 50 candidates) -> deterministic vetoes
(no model) -> two blind checkers (Haiku, independent calls; the second adversarial; words are sent in
small batches, every word answered as its own JSON object) -> top-up once with new categories if fewer
than 200 words survive -> seal: vocab.txt (sorted, one per line), vocab.sha256, report.json.
Stdlib only. Prompts go on stdin. Any call that fails twice (exit status or unparsable output) is a
reject (checkers) or an empty category (writers); both are recorded in report.json.
"""
import argparse, hashlib, json, os, random, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

CATEGORIES = ["kitchen", "office", "tools", "clothing accessories", "toys and games", "sports gear", "music",
              "jewellery", "small electronics", "garden", "bathroom", "craft and sewing", "travel", "school",
              "medicine cabinet", "keepsakes"]
# used once, only if fewer than MIN_WORDS survive
TOPUP_CATEGORIES = ["camping", "photography", "pet care", "cleaning", "hobbies and collecting", "workshop hardware",
                    "reading and writing", "party and celebration"]
MIN_WORDS = 200
N_PER_CATEGORY = 50
BATCH = 10
KEYS = ["portable", "single_countable_noun", "common", "other_main_sense"]
WORD_RE = re.compile(r"^[a-z]{3,12}$")

WRITER_PROMPT = """List {n} candidate words for the category "{cat}".
Each must be: a small object a person can carry and put in a box, a drawer or a bag; ONE lower-case English word
(no spaces, no hyphens); singular; a countable noun; common (an ordinary person knows it).
Give varied objects, not near-duplicates. Reply with ONLY a JSON array of {n} strings and nothing else."""

CHECKER_PROMPT = {
    "A": """You judge single English words. For EACH word below answer, independently, with JSON booleans:
  portable: a person can carry it and put it in a box, a drawer or a bag
  single_countable_noun: it is a single countable noun in the singular (one such thing, two such things)
  common: an ordinary English speaker knows it
  other_main_sense: its most common meaning is NOT this object (it is mainly a verb, a name, a place, a container, a mass noun, a person, an animal...)
Words: {words}
Reply with ONLY a JSON array with one object per word, in the form
{{"word": "...", "portable": true, "single_countable_noun": true, "common": true, "other_main_sense": false}}""",
    "B": """You are a strict, adversarial reviewer of single English words proposed as names of small objects.
For EACH word below, hunt for a reason to reject it: is it mainly a verb, a name, a place, a container,
a mass noun, an animal or a person word? Is it rare, archaic, technical, brand-like or ambiguous? Is it too big
to carry in a bag? Is it not a countable singular noun? Answer, independently for each word, with JSON booleans:
  portable, single_countable_noun, common (true only if you found no reason to doubt it), and
  other_main_sense (true if the word has any other strong everyday sense such as a verb, a name or a place).
Words: {words}
Reply with ONLY a JSON array with one object per word, in the form
{{"word": "...", "portable": true, "single_countable_noun": true, "common": true, "other_main_sense": false}}""",
}


# ------------------------------------------------------------------ model calls

def claude_call(model, prompt, timeout=600):
    """One `claude -p` call, prompt on stdin. Returns the model's text, or raises."""
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--tools", "", "--no-session-persistence"]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"claude exit {r.returncode}: {r.stderr[:300]}")
    try:
        o = json.loads(r.stdout)
        if isinstance(o, dict) and "result" in o:
            if o.get("is_error"):
                raise RuntimeError(f"claude error result: {str(o.get('result'))[:300]}")
            return o["result"] if isinstance(o["result"], str) else json.dumps(o["result"])
        return r.stdout
    except json.JSONDecodeError:
        return r.stdout


def extract_json(text, want):
    """First JSON value of type `want` (list or dict) found in `text`, else None."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                v, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(v, want):
                return v
    return None


def with_retry(fn, parse):
    """Call fn(); parse its text; on any failure retry once; return (parsed or None, error or None)."""
    err = None
    for _ in range(2):
        try:
            p = parse(fn())
            if p is not None:
                return p, None
            err = "unparsable output"
        except Exception as e:  # noqa: BLE001 - recorded, then treated as reject
            err = f"{type(e).__name__}: {e}"
    return None, err


# ------------------------------------------------------------------ stubs (--dry-run)

SYL = ["ba", "do", "ki", "lu", "me", "no", "pa", "ri", "su", "ta", "vo", "ze", "fi", "gor", "min", "pel", "tun", "wex"]

def stub_word(cat, i):
    r = random.Random(f"{cat}/{i}")
    return "".join(r.choice(SYL) for _ in range(r.choice([2, 3])))

def stub_writer(cat, n):
    ws = [stub_word(cat, i) for i in range(n - 5)]
    # deliberately bad entries so every veto fires in the smoke
    return ws + ["Box", "box", "gloves", "to", ws[0]] if n >= 5 else ws

def stub_check(kind, word):
    h = int(hashlib.sha256(f"{kind}/{word}".encode()).hexdigest(), 16)
    bad = h % (7 if kind == "A" else 4) == 0
    return {"word": word, "portable": not bad, "single_countable_noun": True, "common": True, "other_main_sense": bad and h % 2 == 0}


# ------------------------------------------------------------------ stages

def write_candidates(cats, args):
    def one(cat):
        if args.dry_run:
            return cat, stub_writer(cat, N_PER_CATEGORY), None
        prompt = WRITER_PROMPT.format(n=N_PER_CATEGORY, cat=cat)
        def parse(t):
            v = extract_json(t, list)
            return [str(x) for x in v] if v else None
        words, err = with_retry(lambda: claude_call("sonnet", prompt), parse)
        return cat, words or [], err
    with ThreadPoolExecutor(args.concurrency) as ex:
        return list(ex.map(one, cats))


def deterministic_veto(word, exclude, seen):
    """Reason string or None."""
    if not WORD_RE.match(word):
        return "format (^[a-z]{3,12}$)"
    if word.endswith("s"):
        return "ends in s"
    if word in exclude:
        return "in the stream / Test word list"
    if word in seen:
        return "duplicate"
    return None


def check_all(words, args):
    """-> {word: {"A": answer|None, "B": answer|None, "errors": {...}}}"""
    out = {w: {"A": None, "B": None} for w in words}
    batches = [words[i:i + BATCH] for i in range(0, len(words), BATCH)]
    jobs = [(k, b) for k in "AB" for b in batches]
    def one(job):
        kind, b = job
        if args.dry_run:
            return kind, b, {w: stub_check(kind, w) for w in b}, None
        prompt = CHECKER_PROMPT[kind].format(words=json.dumps(b))
        def parse(t):
            v = extract_json(t, list)
            if not v:
                return None
            d = {}
            for o in v:
                if isinstance(o, dict) and isinstance(o.get("word"), str):
                    d[o["word"].strip().lower()] = o
            return d if d else None
        d, err = with_retry(lambda: claude_call("haiku", prompt), parse)
        return kind, b, d or {}, err
    with ThreadPoolExecutor(args.concurrency) as ex:
        for kind, b, d, err in ex.map(one, jobs):
            for w in b:
                a = d.get(w)
                out[w][kind] = a if a is not None else {"error": err or "word missing from checker reply"}
    return out


def passes(a):
    if not a or "error" in a:
        return False
    try:
        return all(a.get(k) is True for k in ("portable", "single_countable_noun", "common")) and a.get("other_main_sense") is False
    except Exception:  # noqa: BLE001
        return False


def run_round(cats, args, exclude, seen, report, topup):
    kept = []
    written = write_candidates(cats, args)
    cand = []  # (word, category) in order, deterministic vetoes applied
    for cat, words, err in written:
        report["categories"].append({"category": cat, "topup": topup, "requested": N_PER_CATEGORY, "returned": len(words), "error": err})
        for raw in words:
            w = raw.strip() if isinstance(raw, str) else str(raw)
            reason = deterministic_veto(w, exclude, seen)
            if reason:
                report["words"].append({"word": w, "category": cat, "topup": topup, "kept": False, "reasons": [reason]})
                continue
            seen.add(w)
            cand.append((w, cat))
    ans = check_all([w for w, _ in cand], args)
    for w, cat in cand:
        a, b = ans[w]["A"], ans[w]["B"]
        reasons = [f"checker {k} rejected" for k, x in (("A", a), ("B", b)) if not passes(x)]
        for k, x in (("A", a), ("B", b)):
            if x and "error" in x:
                reasons.append(f"checker {k} error: {x['error']}")
        report["words"].append({"word": w, "category": cat, "topup": topup, "kept": not reasons, "reasons": reasons, "checker_A": a, "checker_B": b})
        if not reasons:
            kept.append(w)
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude-words", required=True, help="file from `ent1b --dump-stream-words`, one lower-case word per line")
    ap.add_argument("--out-dir", default=HERE, help="where vocab.txt, vocab.sha256, report.json go (default: this directory)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="offline stub writers and checkers; no model calls")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sealed vocab.sha256")
    args = ap.parse_args()
    if args.dry_run and os.path.abspath(args.out_dir) == HERE:
        sys.exit("--dry-run needs an explicit --out-dir (it must never write the sealed vocabulary)")
    os.makedirs(args.out_dir, exist_ok=True)
    seal = os.path.join(args.out_dir, "vocab.sha256")
    if os.path.exists(seal) and not args.force:
        sys.exit(f"{seal} exists: refusing to rebuild a sealed vocabulary (use --force)")
    exclude = {l.strip().lower() for l in open(args.exclude_words) if l.strip()}
    if len(exclude) < 100:
        sys.exit(f"exclusion list has only {len(exclude)} words: expected the full stream list")
    report = {"dry_run": args.dry_run, "exclude_words": len(exclude), "categories": [], "words": []}
    seen = set()
    kept = run_round(CATEGORIES, args, exclude, seen, report, False)
    report["count_before_topup"] = len(kept)
    if len(kept) < MIN_WORDS:
        print(f"only {len(kept)} words survived (< {MIN_WORDS}): topping up once with new categories", file=sys.stderr)
        kept += run_round(TOPUP_CATEGORIES, args, exclude, seen, report, True)
        report["topped_up"] = True
    else:
        report["topped_up"] = False
    vocab = sorted(set(kept))
    report["count"] = len(vocab)
    rejected = {}
    for w in report["words"]:
        if not w["kept"]:
            for r in w["reasons"]:
                rejected[r.split(":")[0]] = rejected.get(r.split(":")[0], 0) + 1
    report["rejections_by_reason"] = rejected
    data = "".join(w + "\n" for w in vocab).encode()
    digest = hashlib.sha256(data).hexdigest()
    with open(os.path.join(args.out_dir, "vocab.txt"), "wb") as f:
        f.write(data)
    with open(seal, "w") as f:
        f.write(f"{digest}  vocab.txt\n")
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(f"{len(vocab)} words sealed, sha256 {digest}; rejections: {rejected}")
    if len(vocab) < MIN_WORDS:
        print(f"WARNING: only {len(vocab)} words after top-up (expected 300 to 600)", file=sys.stderr)


if __name__ == "__main__":
    main()
