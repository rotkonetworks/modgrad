#!/usr/bin/env python3
"""RT-2 generated process paragraphs (docs/design/rt2-generated-paragraphs.md, "Generated paragraphs").

  python3 -I benchmarks/rt2/build_paragraphs.py [--concurrency 4] [--propara DIR]
  python3 -I benchmarks/rt2/build_paragraphs.py --dry-run --out-dir DIR [--topics-limit N]   (no model calls; stubs)
  python3 -I benchmarks/rt2/build_paragraphs.py --self-check                                  (no model calls; vetoes)

Stages: writers (Sonnet; per topic three `claude -p` calls of five paragraphs, each with its change grid) ->
deterministic vetoes (no model) -> two blind solvers (Sonnet; given only the sentences and the participant list, one
call per writer call per solver, each paragraph answered as its own object) -> acceptance (both solvers' change sets
equal the writer's exactly) -> duplicate-first-sentence veto in a fixed order -> seal: paragraphs.jsonl (ProPara's
fields para_id, sentence_texts, participants, states), paragraphs.sha256, report.json.

Change set of a grid = the (participant, sentence k) pairs whose label differs between step k-1 and k, labels compared
after strip + lower-case. The sealed grid has its labels stripped and lower-cased so that the exact string compare of
rt2.rs sees the same change set.
Worked example in every prompt: the first ProPara TRAIN paragraph with >= 4 participants and both a creation and a
destruction (fixed rule; never a test paragraph). ProPara data is only parsed (JSON), never executed.
Stdlib only. Every `claude -p` runs with its working directory set to an empty temporary directory, prompt on stdin,
no tools, no session persistence. A call that fails twice (exit status or unparsable output) is recorded in
report.json and its paragraphs are rejected.
"""
import argparse, hashlib, json, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROPARA_DEFAULTS = [os.path.expanduser("~/rotko/propara-ro/src/data/emnlp18"), "/root/propara/emnlp18"]
MODEL = "sonnet"
CALLS_PER_TOPIC = 3
PER_CALL = 5
N_SENT = (5, 9)
N_PART = (3, 6)
GRAM = 8

ANGLES = [
    "the standard textbook account of the whole process",
    "one particular case or setting of the process (a specific place, organism, machine or recipe), still told as a process",
    "a stage-by-stage account that follows the materials as they are created, used up, moved or broken down",
]

WRITER_PROMPT = """You write short process paragraphs with gold annotations for a research data set (the ProPara style).

PARAGRAPHS. Each paragraph describes one process in {sent_min} to {sent_max} sentences, simple present tense, about one step per sentence, plain
factual English, as a crowdworker would write it. Each paragraph has {part_min} to {part_max} PARTICIPANTS: the things whose location or existence the
process changes (for example "water", "seed", "dough"). Write the paragraph so that natural prose is used: pronouns ("it", "they"), descriptions
("the mixture", "the resulting liquid"), and steps without a subject ("Is then pressed into a mold.") wherever they are natural, so that a step often
changes a participant WITHOUT naming it. Do not make every step name its participant.

GRID. Next to each paragraph give, for each participant, a list of n+1 labels, n = number of sentences: label 0 is the state before the first
sentence, label k the state after sentence k. A label is the participant's LOCATION as a short lower-case noun phrase taken from the text or its
obvious context (e.g. "ground", "cloud", "atmosphere"), or "-" if the participant does not exist at that moment (not yet created, or destroyed or
consumed), or "?" if it exists but its location is not known. A participant CHANGES at sentence k when its label after k differs from its label
before k: it moves (location to another location), is created ("-" to a location), is destroyed ("-" afterwards), or becomes unknown or known.
Use exactly the same wording for the same place every time, and change a label ONLY at a sentence that really changes it. Every participant must
change at least once. The participants list gives each participant as a noun phrase; alternative names for the same thing are joined with "; ".

WORKED EXAMPLE (a ProPara training paragraph; only its format and conventions matter, do not reuse its content):
{example}

TASK. Topic: "{topic}". Focus of this batch: {angle}. Write {n} DIFFERENT paragraphs on this topic (different first sentences, different participants
where possible, different lengths between {sent_min} and {sent_max}). Reply with ONLY a JSON array of {n} objects of exactly this form and nothing
else (plain ASCII, no markdown):
{{"sentences": [...], "participants": [...], "states": [[...], ...]}}
where states[i] is the list of n+1 labels of participants[i]."""

SOLVER_PROMPT = """You annotate process paragraphs for a research data set (the ProPara style). For each numbered paragraph below you are given its
sentences and its participants (alternative names of one participant are joined with "; "). Read only what is given and produce, for each
participant, the list of n+1 labels, n = number of sentences: label 0 is the state before sentence 1, label k the state after sentence k.
A label is the participant's LOCATION as a short lower-case noun phrase (e.g. "ground", "cloud", "atmosphere"), or "-" if the participant does not
exist at that moment (not yet created, or destroyed or consumed), or "?" if it exists but its location is not known. A participant CHANGES at
sentence k when its label after k differs from its label before k (it moves, is created, is destroyed, or becomes unknown or known). Use exactly the
same wording for the same place every time and change a label ONLY at a sentence that really changes it. Sentences may change a participant
without naming it (pronouns, descriptions, a missing subject): read each sentence in the context of the ones before it.{extra}

WORKED EXAMPLE (a ProPara training paragraph):
{example}

PARAGRAPHS:
{items}

Reply with ONLY a JSON array with one object per paragraph, in the form {{"id": 1, "states": [[...], ...]}} where states[i] is the label list of
participant i (in the order given). Nothing else."""
SOLVER_EXTRA = {"A": "", "B": "\nWhen you have finished a paragraph, re-read every sentence once more and check each cell of your grid against it before you answer."}

_CWD = None  # the empty working directory of every `claude -p`


# ------------------------------------------------------------------ data

def load_jsonl(path):
    text = open(path, encoding="utf-8").read()
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def find_propara(arg):
    cands = [arg] if arg else PROPARA_DEFAULTS
    for c in cands:
        if c and os.path.exists(os.path.join(c, "grids.v1.test.json")):
            return c
    sys.exit("ProPara emnlp18 directory not found (tried %s): pass --propara DIR" % ", ".join(c for c in cands if c))


def worked_example(train):
    """First TRAIN paragraph with >= 4 participants, a creation ('-' -> x) and a destruction (x -> '-'), fixed rule."""
    for i, p in enumerate(train):
        if len(p["participants"]) < 4:
            continue
        cr = de = False
        for st in p["states"]:
            for a, b in zip(st, st[1:]):
                if a == "-" and b not in ("-", "?"):
                    cr = True
                if a not in ("-", "?") and b == "-":
                    de = True
        if cr and de:
            return i, p
    sys.exit("no train paragraph satisfies the worked-example rule")


def fmt_example(p):
    rows = ",\n  ".join(json.dumps(r, ensure_ascii=False) for r in p["states"])
    return ('{"sentences": %s,\n "participants": %s,\n "states": [\n  %s]}'
            % (json.dumps(p["sentence_texts"], ensure_ascii=False), json.dumps(p["participants"], ensure_ascii=False), rows))


def words(s):
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+", s)]


def grams(s):
    w = words(s)
    return {tuple(w[i:i + GRAM]) for i in range(len(w) - GRAM + 1)}


def norm(label):
    return label.strip().lower()


MAX_DISPUTED = 2  # RT-2 amendment: cells on which writer and solvers may disagree (majority is gold)


def change_set(states):
    """{(participant, k)}, k = 1..n: label after k differs from the label before k (strip + lower-case)."""
    return {(i, k) for i, row in enumerate(states) for k in range(1, len(row)) if norm(row[k - 1]) != norm(row[k])}


# ------------------------------------------------------------------ model calls (as benchmarks/var2/build_wordings.py)

def claude_call(model, prompt, timeout=900):
    cmd = ["claude", "-p", "--model", model, "--output-format", "json", "--tools", "", "--no-session-persistence"]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=_CWD)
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
    """fn() -> text; parse(text) -> value or None; retry once on any failure; (value or None, error or None)."""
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


# ------------------------------------------------------------------ deterministic vetoes

def check_paragraph(c, test_grams):
    """c: parsed writer object (any JSON). Returns (clean paragraph dict, None) or (None, reason)."""
    if not isinstance(c, dict):
        return None, "malformed: not an object"
    s, p, st = c.get("sentences"), c.get("participants"), c.get("states")
    if not (isinstance(s, list) and isinstance(p, list) and isinstance(st, list)):
        return None, "malformed: sentences / participants / states missing"
    if not all(isinstance(x, str) for x in s + p):
        return None, "malformed: non-string sentence or participant"
    if not all(isinstance(r, list) and all(isinstance(x, str) for x in r) for r in st):
        return None, "malformed: states is not a list of string lists"
    s = [re.sub(r"\s+", " ", x).strip() for x in s]
    p = [re.sub(r"\s*;\s*", "; ", x).strip() for x in p]
    if not N_SENT[0] <= len(s) <= N_SENT[1]:
        return None, "sentence count outside %d-%d" % N_SENT
    if not N_PART[0] <= len(p) <= N_PART[1]:
        return None, "participant count outside %d-%d" % N_PART
    if any(not words(x) for x in s):
        return None, "malformed: a sentence without a word"
    if any(not [q for q in x.split(";") if q.strip()] for x in p):
        return None, "malformed: an empty participant"
    if len(st) != len(p) or any(len(r) != len(s) + 1 for r in st):
        return None, "grid shape does not match sentences and participants"
    st = [[norm(x) for x in r] for r in st]
    if any(x == "" for r in st for x in r):
        return None, "malformed: an empty label"
    ch = change_set(st)
    if any(not any(pi == i for pi, _ in ch) for i in range(len(p))):
        return None, "a participant never changes"
    for x in s:
        if grams(x) & test_grams:
            return None, "shares an %d-word sequence with a ProPara test sentence" % GRAM
    return dict(sentences=s, participants=p, states=st), None


# ------------------------------------------------------------------ stubs (--dry-run)

STUB_NAMES = ["rock", "sand", "water", "ash", "seed", "dough", "steam", "oil"]


def stub_rng(*key):
    return random.Random(int(hashlib.sha256("/".join(map(str, key)).encode()).hexdigest()[:12], 16))


def stub_grid(sentences, participants, flip=None):
    """Blind rule used by both stub writer and stub solver: a participant changes at the sentences that name it."""
    n = len(sentences)
    sw = [set(words(x)) for x in sentences]
    rows = []
    for pi, name in enumerate(participants):
        nw = set(words(name))
        lab, row = "-", ["-"]
        for k in range(n):
            if nw & sw[k] and not (flip and flip == (pi, k + 1)):
                lab = "loc%d" % (k + 1)
            row.append(lab)
        rows.append(row)
    return rows


def stub_writer(topic, call, test_sents):
    out = []
    for j in range(PER_CALL):
        r = stub_rng("w", topic, call, j)
        n = r.choice([4, 5, 5, 6, 7, 8, 9, 10])
        np_ = r.choice([2, 3, 4, 5, 6, 7])
        names = ["%s%d" % (r.choice(STUB_NAMES), (call * 10 + j) * 7 + i) for i in range(np_)]
        sents = ["The %s of the %s moves into place %d." % (names[k % np_], topic.split()[-1], k) for k in range(n)]
        sents[0] = "Stub %s %d %d starts with the %s." % (topic, call, j, names[0])
        if j == 4 and call == 0 and test_sents:
            sents[1] = test_sents[0]  # exercises the test-overlap veto when the sentence has >= 8 words
        out.append({"sentences": sents, "participants": names, "states": stub_grid(sents, names)})
    return out


def stub_solver(which, sentences, participants):
    r = stub_rng("s", which, "|".join(sentences))
    flip = None
    if r.random() < 0.25:  # a disagreeing solver: one change missed
        flip = (r.randrange(len(participants)), r.randrange(1, len(sentences) + 1))
    return stub_grid(sentences, participants, flip)


# ------------------------------------------------------------------ pipeline

def run_job(job, ctx):
    """One writer call and the solver calls on its surviving paragraphs. Returns a result dict (no shared state)."""
    ti, topic, call = job
    res = dict(topic_index=ti, topic=topic, call=call, writer_error=None, proposed=0, rejected=[], candidates=[], solver_calls=0, solver_errors=[])
    if ctx["dry"]:
        raw = stub_writer(topic, call, ctx["test_sents"])
    else:
        prompt = WRITER_PROMPT.format(sent_min=N_SENT[0], sent_max=N_SENT[1], part_min=N_PART[0], part_max=N_PART[1], example=ctx["example"],
                                      topic=topic, angle=ANGLES[call % len(ANGLES)], n=PER_CALL)
        raw, err = with_retry(lambda: claude_call(MODEL, prompt), lambda t: extract_json(t, list))
        if raw is None:
            res["writer_error"] = err
            return res
    raw = raw[:PER_CALL]
    res["proposed"] = len(raw)
    good = []
    for idx, c in enumerate(raw):
        par, why = check_paragraph(c, ctx["test_grams"])
        s0 = c.get("sentences") if isinstance(c, dict) else None
        first = s0[0] if isinstance(s0, list) and s0 and isinstance(s0[0], str) else ""
        if why:
            res["rejected"].append(dict(topic=topic, call=call, index=idx, reason=why, first_sentence=first))
        else:
            par["index"] = idx
            good.append(par)
    if not good:
        return res
    grids_by = {}
    chg = {}  # (solver, position in good) -> change set, or None if the call failed / the grid is malformed
    for which in ("A", "B"):
        if ctx["dry"]:
            grids = [stub_solver(which, g["sentences"], g["participants"]) for g in good]
            res["solver_calls"] += 1
        else:
            items = "\n\n".join("Paragraph %d\nSentences:\n%s\nParticipants: %s" % (
                i + 1, "\n".join("%d. %s" % (k + 1, s) for k, s in enumerate(g["sentences"])), json.dumps(g["participants"], ensure_ascii=False))
                for i, g in enumerate(good))
            prompt = SOLVER_PROMPT.format(extra=SOLVER_EXTRA[which], example=ctx["example"], items=items)
            out, err = with_retry(lambda: claude_call(MODEL, prompt), lambda t: extract_json(t, list))
            res["solver_calls"] += 1
            if out is None:
                res["solver_errors"].append(dict(solver=which, error=err))
                grids = [None] * len(good)
            else:
                by = {o.get("id"): o.get("states") for o in out if isinstance(o, dict)}
                grids = [by.get(i + 1) for i in range(len(good))]
        for i, (g, grid) in enumerate(zip(good, grids)):
            ok = (isinstance(grid, list) and len(grid) == len(g["participants"])
                  and all(isinstance(r, list) and len(r) == len(g["sentences"]) + 1 and all(isinstance(x, str) for x in r) for r in grid))
            chg[(which, i)] = change_set(grid) if ok else None
            grids_by[(which, i)] = [[norm(x) for x in r] for r in grid] if ok else None
    for i, g in enumerate(good):
        # Amendment (2026-11-21, before the real build): gold = per-cell majority of writer, A and B; accept when at most
        # MAX_DISPUTED cells are disputed and one annotator's grid has exactly the majority change set (that grid is stored).
        want0 = change_set(g["states"])
        if chg[("A", i)] is not None and chg[("B", i)] is not None:
            votes = [want0, chg[("A", i)], chg[("B", i)]]
            cells = set().union(*votes)
            major = {c for c in cells if sum(c in v for v in votes) >= 2}
            disputed = sum(1 for c in cells if 0 < sum(c in v for v in votes) < 3)
            pick = next((gr for v, gr in zip(votes, [g["states"], grids_by[("A", i)], grids_by[("B", i)]]) if v == major), None)
            if disputed <= MAX_DISPUTED and pick is not None and all(any(norm(r[k - 1]) != norm(r[k]) for k in range(1, len(r))) for r in pick):
                res["candidates"].append(dict(topic=topic, call=call, index=g["index"], sentences=g["sentences"], participants=g["participants"],
                                              states=[[norm(x) for x in r] for r in pick], disputed_cells=disputed))
                continue
        want = change_set(g["states"])
        why = None
        for which in ("A", "B"):
            c = chg[(which, i)]
            if c is None:
                why = "solver %s call failed or output malformed" % which
                break
            if c != want:
                why = "solver %s change set differs from the writer's" % which
                break
        if why:
            sets = {k: (sorted(map(list, v)) if v is not None else None) for k, v in (("writer", want), ("A", chg[("A", i)]), ("B", chg[("B", i)]))}
            res["rejected"].append(dict(topic=topic, call=call, index=g["index"], reason=why, first_sentence=g["sentences"][0],
                                        sentences=g["sentences"], participants=g["participants"], change_sets=sets))
        else:
            res["candidates"].append(dict(topic=topic, call=call, index=g["index"], sentences=g["sentences"], participants=g["participants"], states=g["states"]))
    return res


def build(args, topics, test_grams, test_sents, example_text):
    ctx = dict(dry=args.dry_run, test_grams=test_grams, test_sents=test_sents, example=example_text)
    jobs = [(ti, t, c) for ti, t in enumerate(topics) for c in range(CALLS_PER_TOPIC)]
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        results = list(ex.map(lambda j: run_job(j, ctx), jobs))  # ordered: the seal never depends on completion order
    results.sort(key=lambda r: (r["topic_index"], r["call"]))
    seen, accepted, rejected = set(), [], []
    per_topic = {t: dict(proposed=0, accepted=0) for t in topics}
    n_writer_failed = n_solver_calls = n_solver_failed = 0
    for r in results:
        n_solver_calls += r["solver_calls"]
        n_solver_failed += len(r["solver_errors"])
        per_topic[r["topic"]]["proposed"] += r["proposed"]
        if r["writer_error"]:
            n_writer_failed += 1
            rejected.append(dict(topic=r["topic"], call=r["call"], index=None, reason="writer call failed: " + r["writer_error"], first_sentence=""))
        rejected += r["rejected"]
        for c in sorted(r["candidates"], key=lambda c: c["index"]):
            key = re.sub(r"\s+", " ", c["sentences"][0].strip().lower())
            if key in seen:
                rejected.append(dict(topic=c["topic"], call=c["call"], index=c["index"], reason="duplicate first sentence", first_sentence=c["sentences"][0]))
                continue
            seen.add(key)
            accepted.append(c)
            per_topic[c["topic"]]["accepted"] += 1
    return accepted, rejected, per_topic, dict(writer_calls=len(results), writer_calls_failed=n_writer_failed, solver_calls=n_solver_calls, solver_calls_failed=n_solver_failed)


def stats_of(accepted):
    ch = unnamed = 0
    kinds = dict(move=0, create=0, destroy=0, unknown=0)
    for c in accepted:
        sw = [set(words(s)) for s in c["sentences"]]
        for name, row in zip(c["participants"], c["states"]):
            nw = set()
            for nm in name.split(";"):
                nw |= set(words(nm))
            for k in range(1, len(row)):
                if row[k - 1] != row[k]:
                    ch += 1
                    unnamed += 0 if nw & sw[k - 1] else 1
                    a, b = row[k - 1], row[k]
                    kinds["unknown" if "?" in (a, b) else "create" if a == "-" else "destroy" if b == "-" else "move"] += 1
    return dict(changes=ch, changes_unnamed=unnamed, unnamed_fraction=(unnamed / ch if ch else None), changes_by_kind=kinds,
                sentences=sum(len(c["sentences"]) for c in accepted), participants=sum(len(c["participants"]) for c in accepted))


# ------------------------------------------------------------------ self check

def self_check(test_grams):
    ok = dict(sentences=["Water %s the ground." % w for w in ["enters", "leaves", "soaks", "reaches", "fills"]], participants=["water", "soil", "mud"],
              states=[["-", "ground", "-", "ground", "pipe", "pipe"], ["a", "a", "b", "b", "b", "c"], ["-", "-", "-", "x", "x", "y"]])
    p, why = check_paragraph(ok, test_grams)
    assert p and not why, why
    bad = lambda **kw: check_paragraph(dict(ok, **kw), test_grams)[1]
    assert bad(sentences=ok["sentences"][:4], states=[r[:5] for r in ok["states"]]).startswith("sentence count")
    assert bad(participants=ok["participants"][:2], states=ok["states"][:2]).startswith("participant count")
    assert bad(states=[r[:-1] for r in ok["states"]]).startswith("grid shape")
    assert bad(states=[ok["states"][0], ["a"] * 6, ok["states"][2]]) == "a participant never changes"
    assert bad(states=[ok["states"][0], [" A ", "a", "A", "a ", "a", "a"], ok["states"][2]]) == "a participant never changes"  # case/space-only differences are no change
    t = sorted(test_grams)[0]
    assert "ProPara test" in (bad(sentences=["Then " + " ".join(t) + " again."] + ok["sentences"][1:]) or "")
    assert change_set([["-", "A ", "a", "b"]]) == {(0, 1), (0, 3)}
    assert grams("one two three four five six seven eight") == {tuple("one two three four five six seven eight".split())}
    assert grams("one two three four five six seven") == set()
    print("self-check OK (%d test %d-grams)" % (len(test_grams), GRAM))


# ------------------------------------------------------------------ main

def main():
    global _CWD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=HERE, help="where paragraphs.jsonl, paragraphs.sha256, report.json go (default: this directory)")
    ap.add_argument("--topics", default=os.path.join(HERE, "topics.txt"))
    ap.add_argument("--propara", help="ProPara emnlp18 directory (default: %s)" % " or ".join(PROPARA_DEFAULTS))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="offline stub writer and solvers; no model calls; needs --out-dir")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sealed paragraphs.sha256")
    ap.add_argument("--topics-limit", type=int, help="(--dry-run only) use only the first N topics")
    ap.add_argument("--self-check", action="store_true", help="no model calls: unit checks of the vetoes")
    args = ap.parse_args()

    pdir = find_propara(args.propara)
    test = load_jsonl(os.path.join(pdir, "grids.v1.test.json"))
    train = load_jsonl(os.path.join(pdir, "grids.v1.train.json"))
    test_sents = [s for p in test for s in p["sentence_texts"]]
    test_grams = set()
    for s in test_sents:
        test_grams |= grams(s)
    if args.self_check:
        self_check(test_grams)
        return
    ex_i, ex = worked_example(train)
    example_text = fmt_example(ex)

    if args.topics_limit is not None and os.path.abspath(args.out_dir) == HERE:
        sys.exit("--topics-limit needs an explicit --out-dir (a partial build must never write the sealed paragraphs)")
    if args.dry_run and os.path.abspath(args.out_dir) == HERE:
        sys.exit("--dry-run needs an explicit --out-dir (it must never write the sealed paragraphs)")
    topics = [l.strip() for l in open(args.topics, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
    if len(set(topics)) != len(topics):
        sys.exit("duplicate topics in %s" % args.topics)
    topics_sha = hashlib.sha256(open(args.topics, "rb").read()).hexdigest()
    if args.topics_limit is not None:
        topics = topics[:args.topics_limit]
    os.makedirs(args.out_dir, exist_ok=True)
    seal = os.path.join(args.out_dir, "paragraphs.sha256")
    if os.path.exists(seal) and not args.force:
        sys.exit(f"{seal} exists: refusing to rebuild sealed paragraphs (use --force)")
    self_check(test_grams)

    _CWD = tempfile.mkdtemp(prefix="rt2_claude_cwd_")  # empty: no repository instructions reach the writers or solvers
    try:
        accepted, rejected, per_topic, calls = build(args, topics, test_grams, test_sents, example_text)
    finally:
        shutil.rmtree(_CWD, ignore_errors=True)

    lines = [json.dumps(dict(para_id="gen-%d" % n, sentence_texts=c["sentences"], participants=c["participants"], states=c["states"]))
             for n, c in enumerate(accepted)]
    data = ("\n".join(lines) + "\n" if lines else "").encode()
    digest = hashlib.sha256(data).hexdigest()
    with open(os.path.join(args.out_dir, "paragraphs.jsonl"), "wb") as f:
        f.write(data)
    with open(seal, "w") as f:
        f.write(f"{digest}  paragraphs.jsonl\n")
    by_reason = {}
    for r in rejected:
        k = r["reason"].split(":")[0]
        by_reason[k] = by_reason.get(k, 0) + 1
    proposed = sum(v["proposed"] for v in per_topic.values())
    report = dict(dry_run=args.dry_run, model=MODEL, topics=len(topics), topics_file_sha256=topics_sha, calls_per_topic=CALLS_PER_TOPIC, paragraphs_per_call=PER_CALL,
                  worked_example=dict(train_index=ex_i, para_id=ex["para_id"]), test_8grams=len(test_grams), claude_calls=calls,
                  proposed=proposed, accepted=len(accepted), acceptance_rate=(len(accepted) / proposed if proposed else None),
                  target_met_1500=len(accepted) >= 1500, rejections_by_reason=by_reason, rejections=rejected, per_topic=per_topic,
                  accepted_stats=stats_of(accepted), sha256=digest)
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(f"sealed {len(accepted)} of {proposed} proposed paragraphs, sha256 {digest}; rejections: {by_reason}")
    if len(accepted) < 1500:
        print(f"WARNING: only {len(accepted)} accepted (< 1500 target); recorded in report.json", file=sys.stderr)


if __name__ == "__main__":
    main()
