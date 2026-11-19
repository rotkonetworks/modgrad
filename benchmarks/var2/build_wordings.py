#!/usr/bin/env python3
"""VAR-2 wording pipeline (docs/design/var2-generated-wordings.md, "Wordings").

  python3 -I benchmarks/var2/build_wordings.py [--concurrency 4]
  python3 -I benchmarks/var2/build_wordings.py --dry-run --out-dir DIR      (no model calls; stub writers and checkers)
  python3 -I benchmarks/var2/build_wordings.py --self-check                 (no model calls; vetoes and the Test-template copy)

Stages: writers (Sonnet, one `claude -p` call per (event type, register): 25 one-sentence templates; 12 registers
per type) -> deterministic vetoes (no model) -> two blind checkers (Haiku, ten templates per call, each answered
as its own JSON object; the template is filled with Sam / widget / the tin / the crate; the second is adversarial)
-> one top-up round with new registers (per type) if fewer than 60 survive -> seal: wordings.json
({"move": [...], "discard": [...]}, each sorted), wordings.sha256, report.json.
Event types: move (slots {A} actor, {I} item, {F} from-container, {T} to-container), discard ({A}, {I}).
Stdlib only. Every `claude -p` runs with its working directory set to an empty temporary directory, prompt on stdin,
no tools, no session persistence. A call that fails twice (exit status or unparsable output) is a reject (checker)
or an empty batch (writer); both are recorded in report.json.
"""
import argparse, hashlib, json, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_TRACK = os.path.join(HERE, "..", "..", "crates", "modgrad-lm-memory-bench", "src", "state_track.rs")

# the four Test templates of each INVENTORY event type (index 3 is the held-out form); `--self-check` and every real
# build compare these with state_track.rs
TEST_TEMPLATES = {
    "move": ["{A} moves the {I} from {F} to {T}.", "{A} takes the {I} out of {F} and puts it in {T}.",
             "The {I} goes from {F} to {T}; {A} did it.", "Log: {I} relocated, {F} -> {T} (by {A})."],
    "discard": ["{A} throws the {I} away.", "The {I} is thrown out by {A}.", "{A} gets rid of the {I} for good.", "Log: {I} discarded (by {A})."],
}
RUST_NAME = {"move": "T_MOVE", "discard": "T_GONE"}
SLOTS = {"move": ["{A}", "{I}", "{F}", "{T}"], "discard": ["{A}", "{I}"]}
FILL = {"{A}": "Sam", "{I}": "widget", "{F}": "the tin", "{T}": "the crate"}
EVENT = {"move": "Sam moved the widget from the tin to the crate.",
         "discard": "Sam threw the widget away: the widget is gone for good (it is not in the tin, the crate or anywhere else)."}
SLOT_DESC = {"move": "{A} is the person who acts (a name, e.g. Sam), {I} is the item as a BARE noun with no article (e.g. widget), so write 'the {I}' or 'a {I}' wherever English needs an article; {F} is the container it was in and {T} the container it goes to, both already with their article (e.g. the tin, the crate)",
             "discard": "{A} is the person who acts (a name, e.g. Sam), {I} is the item that gets thrown away, as a BARE noun with no article (e.g. widget), so write 'the {I}' or 'a {I}' wherever English needs an article"}

REGISTERS = ["plain report", "log line", "diary entry", "inventory note", "chat message", "passive voice",
             "item first", "destination first", "terse", "long", "question and answer", "past perfect"]
# discard has no destination: its eighth register puts the outcome first instead
REGISTER_ALIAS = {("discard", "destination first"): "outcome first (that the item is gone)"}
TOPUP_REGISTERS = ["news bulletin", "formal minutes", "text message", "instruction to a helper", "radio call",
                   "checklist entry", "storytelling", "warehouse shorthand"]
MIN_PER_TYPE = 60
N_PER_BATCH = 25
BATCH = 10
LEN_MIN, LEN_MAX = 20, 160

WRITER_PROMPT = """Write {n} different one-sentence templates in the register "{reg}".
Each template reports exactly one event: {event_desc}
It uses these slots, each EXACTLY ONCE and written exactly like this: {slots} ({slot_desc}). No other braces.
Rules: one sentence; state that event and NOTHING else (no reason, no time, no feeling, no extra object, no second action);
past or present tense as the register suggests; plain ASCII; do not start with the word "Log"; no arrows; no line breaks.
Vary the sentence shapes and the order of the slots; do not repeat yourself.
Reply with ONLY a JSON array of {n} strings and nothing else."""
EVENT_DESC = {"move": "the actor moves the item from one container to another",
              "discard": "the actor throws the item away, and it is gone for good"}

SCHEMA = """  id: the sentence number
  states_event: true if the sentence says that this event happened
  from: where the widget was before, according to the sentence alone (short string, or null if the sentence does not say)
  to: where the widget went, according to the sentence alone (short string, or null if it does not say)
  gone: true if the sentence says the widget was thrown away / is gone
  extra_claim: true if the sentence claims anything beyond this event (a reason, a time, a feeling, a second action, another object, an opinion)
  grammatical: true if it is a grammatical English sentence"""
CHECKER_PROMPT = {
    "A": """You check sentences for a data set. Each numbered sentence below is supposed to report this single event:
{event}
(Sam is a person, the widget is a small object; the tin and the crate are containers.)
For EACH sentence answer, independently, with one JSON object with these keys:
{schema}
Sentences:
{items}
Reply with ONLY a JSON array with one object per sentence, in the form
{{"id": 1, "states_event": true, "from": "the tin", "to": "the crate", "gone": false, "extra_claim": false, "grammatical": true}}""",
    "B": """You are a strict, adversarial reviewer of sentences for a data set. Each numbered sentence below is supposed to report
this single event and nothing else:
{event}
(Sam is a person, the widget is a small object; the tin and the crate are containers.)
For EACH sentence hunt for a flaw: could a careful reader be unsure what moved, or from where to where, or whether the widget is gone?
Does it hint at, assume or claim anything else (a reason, a time, a mood, another object, a second action, an opinion)? Is it ungrammatical
or awkward? states_event is true ONLY if the sentence states this event clearly, with no doubt. Answer each sentence independently with one
JSON object with these keys:
{schema}
Sentences:
{items}
Reply with ONLY a JSON array with one object per sentence, in the form
{{"id": 1, "states_event": true, "from": "the tin", "to": "the crate", "gone": false, "extra_claim": false, "grammatical": true}}""",
}

# ---- VAR-3 (docs/design/var3-generated-formats.md): structured formats instead of sentences (--formats) ----
FORMATS = False
F_REGISTERS = ["key-value record", "table row with | separators", "comma-separated row", "shorthand note", "status update",
               "ticket or changelog entry", "ledger entry", "telegram style", "bullet point", "headline", "audit-trail entry",
               "label-colon-value list"]
F_TOPUP_REGISTERS = ["spreadsheet cell text", "packing slip line", "chat bot notification", "field report", "receipt line",
                     "maintenance record", "index card", "form field summary"]
F_WRITER_PROMPT = """Write {n} different one-line templates in the format "{reg}".
Each template is one line of a structured record that reports exactly one event: {event_desc}
It uses these slots, each EXACTLY ONCE and written exactly like this: {slots} ({slot_desc}). No other braces.
In a record a bare {{I}} without an article is fine and expected; {{F}} and {{T}} already carry their article.
Rules: one line, not necessarily a sentence; state that event and NOTHING else (no reason, no time, no date, no feeling, no extra object,
no second action); plain ASCII; do not start with the word "Log"; no arrows (no "->"); no line breaks.
Vary the layout, punctuation and the order of the slots; do not repeat yourself.
Reply with ONLY a JSON array of {n} strings and nothing else."""


def use_formats():
    """Switch the module to VAR-3's structured-format mode."""
    global FORMATS, REGISTERS, TOPUP_REGISTERS, WRITER_PROMPT, SCHEMA, CHECKER_PROMPT
    FORMATS = True
    REGISTERS, TOPUP_REGISTERS, WRITER_PROMPT = F_REGISTERS, F_TOPUP_REGISTERS, F_WRITER_PROMPT
    SCHEMA = SCHEMA.replace("  grammatical: true if it is a grammatical English sentence",
                            "  well_formed: true if a careful reader would read this line as a complete record of this event")
    CHECKER_PROMPT = {k: v.replace('"grammatical": true', '"well_formed": true').replace("Is it ungrammatical\nor awkward?", "Is it malformed\nor unclear as a record?")
                      for k, v in CHECKER_PROMPT.items()}
    assert "well_formed" in SCHEMA and all("well_formed" in v for v in CHECKER_PROMPT.values())


_CWD = None  # the empty working directory of every `claude -p`


# ------------------------------------------------------------------ model calls

def claude_call(model, prompt, timeout=900):
    """One `claude -p` call (cwd = an empty temp dir), prompt on stdin. Returns the model's text, or raises."""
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


# ------------------------------------------------------------------ deterministic vetoes (mirrored by Wordings::validate in state_track.rs)

def fill(t):
    for k, v in FILL.items():
        t = t.replace(k, v)
    return t


def words_no_slots(t):
    """Lower-cased ASCII-alphanumeric words of `t` with every {X} slot removed."""
    t = re.sub(r"\{[^{}]*\}", " ", t.lower())
    return re.findall(r"[a-z0-9]+", t)


def trigrams(t):
    w = words_no_slots(t)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def norm_key(t):
    return " ".join(t.split()).lower()


# Test item nouns / people and the original item nouns / actors / people (state_track.rs, ent1b.rs): a wording that names one
# would leak a Test noun into Train or break renaming (extra veto beyond the spec's list; the var2 binary asserts the same).
NAME_WORDS = {w.lower() for w in ["Lena", "Omar", "Petra", "Hugo", "Yuki", "Dario", "Nadia", "Felix",
              "vase", "coin", "mug", "diary", "glove", "radio", "candle", "atlas", "brooch", "pencil", "clock", "teapot",
              "lamp", "key", "cup", "book", "scarf", "phone", "torch", "map", "ring", "pen", "watch", "kettle",
              "Ana", "Ben", "Chen", "Dora", "Mira", "Kalin", "Tomas", "Joon", "Ifeoma", "Ravi", "Sanna"]}

TEST_TRIGRAMS = {k: set().union(*[trigrams(t) for t in v]) for k, v in TEST_TEMPLATES.items()}


def veto(t, etype, seen):
    """Reason string or None."""
    if "\n" in t or "\r" in t:
        return "line break"
    slots = SLOTS[etype]
    for s in slots:
        if t.count(s) != 1:
            return f"slot {s} not exactly once"
    if t.count("{") != len(slots) or t.count("}") != len(slots):
        return "foreign slot / braces"
    n = len(fill(t))
    if not (LEN_MIN <= n <= LEN_MAX):
        return f"length {n} after filling (need {LEN_MIN}-{LEN_MAX})"
    if trigrams(t) & TEST_TRIGRAMS[etype]:
        return "shares a word trigram with a Test template"
    if "->" in t:
        return "contains ->"
    if t.lstrip().lower().startswith("log:"):
        return "starts with Log:"
    if norm_key(t) in seen:
        return "duplicate"
    hit = NAME_WORDS & set(words_no_slots(t))
    if hit:
        return f"names a Test or original entity: {sorted(hit)}"
    return None


def self_check():
    """Hard-coded Test templates equal state_track.rs; the vetoes behave."""
    src = open(STATE_TRACK, encoding="utf-8").read()
    for et, name in RUST_NAME.items():
        m = re.search(r"const %s: \[&str; 4\] = \[(.*?)\];" % name, src, re.S)
        if not m:
            sys.exit(f"cannot find {name} in {STATE_TRACK}")
        got = [json.loads('"%s"' % s) for s in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))]
        if got != TEST_TEMPLATES[et]:
            sys.exit(f"Test templates of {et} differ from state_track.rs: {got}")
    ok = "{A} delivered the {I} from {F} into {T} during round 3."
    assert veto(ok, "move", set()) is None
    assert veto(ok, "move", {norm_key(ok)}) == "duplicate"
    assert veto("{A} moved the {I} from {F}.", "move", set())
    assert veto("{A} delivered the {I} {I} from {F} into {T} please.", "move", set())
    assert veto("{A} delivered the {I} from {F} into {T} {X} ok.", "move", set())
    assert veto("{A} bin {I}", "discard", set()).startswith("length")
    assert veto("{A} takes the {I} out of {F} and drops it in {T}.", "move", set()).startswith("shares")
    assert veto("{A} gets rid of the {I} now and again.", "discard", set()).startswith("shares")
    assert veto("{A} sent the {I} -> landfill during round 99.", "discard", set()) == "contains ->"
    assert veto("Log: {A} sent the {I} to a landfill during round 98.", "discard", set()) == "starts with Log:"
    assert veto("{A} sent the {I} to a landfill\nduring round 98.", "discard", set()) == "line break"
    assert veto("Dear diary, {A} moved the {I} from {F} into {T}.", "move", set()).startswith("names")
    # the trigram runs over removed slots: "the {I} out of" -> "the out of"
    assert ("the", "out", "of") in trigrams("{A} takes the {I} out of {F}")
    print("self-check OK (Test templates match state_track.rs, vetoes behave)")


# ------------------------------------------------------------------ stubs (--dry-run)

SYL = ["ba", "do", "ki", "lu", "me", "no", "pa", "ri", "su", "ta", "vo", "ze", "fi", "gor", "min", "pel", "tun", "wex"]


def stub_word(seed):
    r = random.Random(seed)
    return "".join(r.choice(SYL) for _ in range(r.choice([2, 3])))


def stub_writer(etype, reg, n):
    r = random.Random(f"{etype}/{reg}")
    out = []
    for i in range(n - 6):
        w1, w2 = stub_word(f"{etype}/{reg}/{i}/a"), stub_word(f"{etype}/{reg}/{i}/b")
        if etype == "move":
            out.append(f"{{A}} {w1} brought the {{I}} from {{F}} into {{T}} as {w2} did.")
        else:
            out.append(f"{{A}} {w1} sent the {{I}} to the landfill while {w2} watched.")
    # deliberately bad entries so every veto fires in the smoke
    sl = " ".join(SLOTS[etype])
    out += [f"{sl} -> {stub_word(reg)} stuff happens here", "Log: " + sl + " happened here today ok", "no slots here at all, just words in a row",
            "short {A}", out[0], TEST_TEMPLATES[etype][1]]
    return out


def stub_check(kind, etype, t):
    h = int(hashlib.sha256(f"{kind}/{etype}/{t}".encode()).hexdigest(), 16)
    bad = h % (6 if kind == "A" else 4) == 0
    a = {"states_event": not bad, "extra_claim": bad and h % 2 == 0, ("well_formed" if FORMATS else "grammatical"): True}
    if etype == "move":
        a.update({"from": "the tin", "to": "the crate", "gone": False})
    else:
        a.update({"from": None, "to": None, "gone": True})
    return a


# ------------------------------------------------------------------ stages

def write_candidates(jobs, args):
    """jobs: [(etype, register, topup)] -> [(etype, register, topup, [str], error)]"""
    def one(job):
        etype, reg, topup = job
        if args.dry_run:
            return etype, reg, topup, stub_writer(etype, reg, N_PER_BATCH), None
        prompt = WRITER_PROMPT.format(n=N_PER_BATCH, reg=REGISTER_ALIAS.get((etype, reg), reg), event_desc=EVENT_DESC[etype],
                                      slots=" ".join(SLOTS[etype]), slot_desc=SLOT_DESC[etype])
        def parse(t):
            v = extract_json(t, list)
            return [str(x) for x in v] if v else None
        ts, err = with_retry(lambda: claude_call("sonnet", prompt), parse)
        return etype, reg, topup, ts or [], err
    with ThreadPoolExecutor(args.concurrency) as ex:
        return list(ex.map(one, jobs))


def check_all(items, args):
    """items: [(etype, template)] -> {(etype, template): {"A": answer|{"error"}, "B": ...}}"""
    out = {it: {"A": None, "B": None} for it in items}
    jobs = []
    for et in SLOTS:
        ts = [t for e, t in items if e == et]
        for k in "AB":
            for i in range(0, len(ts), BATCH):
                jobs.append((k, et, ts[i:i + BATCH]))
    def one(job):
        kind, et, b = job
        if args.dry_run:
            return kind, et, b, {i + 1: stub_check(kind, et, t) for i, t in enumerate(b)}, None
        lines = "\n".join(f"{i + 1}. {fill(t)}" for i, t in enumerate(b))
        prompt = CHECKER_PROMPT[kind].format(event=EVENT[et], schema=SCHEMA, items=lines)
        def parse(t):
            v = extract_json(t, list)
            if not v:
                return None
            d = {}
            for o in v:
                if isinstance(o, dict) and isinstance(o.get("id"), (int, str)):
                    try:
                        d[int(o["id"])] = o
                    except ValueError:
                        pass
            return d or None
        d, err = with_retry(lambda: claude_call("haiku", prompt), parse)
        return kind, et, b, d or {}, err
    with ThreadPoolExecutor(args.concurrency) as ex:
        for kind, et, b, d, err in ex.map(one, jobs):
            for i, t in enumerate(b):
                a = d.get(i + 1)
                out[(et, t)][kind] = a if a is not None else {"error": err or "template missing from checker reply"}
    return out


def mentions(x, word):
    return isinstance(x, str) and word in x.lower()


def passes(etype, a):
    """Kept only if the checker says: the event is stated correctly, grammatical, no extra claim."""
    if not a or "error" in a:
        return False
    form_ok = a.get("well_formed") if FORMATS else a.get("grammatical")
    if a.get("states_event") is not True or form_ok is not True or a.get("extra_claim") is not False:
        return False
    if etype == "move":
        return a.get("gone") is False and mentions(a.get("from"), "tin") and not mentions(a.get("from"), "crate") and mentions(a.get("to"), "crate")
    return a.get("gone") is True


def run_round(registers_by_type, args, seen, report, topup):
    """registers_by_type: {etype: [register]} -> {etype: [kept template]}"""
    kept = {et: [] for et in SLOTS}
    jobs = [(et, reg, topup) for et, regs in registers_by_type.items() for reg in regs]
    cand = []  # (etype, template, register), deterministic vetoes applied
    for et, reg, tp, ts, err in write_candidates(jobs, args):
        report["batches"].append({"type": et, "register": reg, "topup": tp, "requested": N_PER_BATCH, "returned": len(ts), "error": err})
        for raw in ts:
            t = " ".join(raw.split()) if isinstance(raw, str) and "\n" not in raw else raw
            reason = veto(t, et, seen[et])
            if reason:
                report["templates"].append({"type": et, "register": reg, "topup": tp, "text": raw, "kept": False, "reasons": [reason]})
                continue
            seen[et].add(norm_key(t))
            cand.append((et, t, reg))
    ans = check_all([(et, t) for et, t, _ in cand], args)
    for et, t, reg in cand:
        a, b = ans[(et, t)]["A"], ans[(et, t)]["B"]
        reasons = [f"checker {k} rejected" for k, x in (("A", a), ("B", b)) if not passes(et, x)]
        for k, x in (("A", a), ("B", b)):
            if x and "error" in x:
                reasons.append(f"checker {k} error: {x['error']}")
        report["templates"].append({"type": et, "register": reg, "topup": topup, "text": t, "kept": not reasons, "reasons": reasons, "checker_A": a, "checker_B": b})
        if not reasons:
            kept[et].append(t)
    return kept


def main():
    global _CWD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=HERE, help="where wordings.json, wordings.sha256, report.json go (default: this directory)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="offline stub writers and checkers; no model calls")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sealed wordings.sha256")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--registers", type=int, default=12, help="(--dry-run only) use only the first N registers, to exercise the top-up")
    ap.add_argument("--formats", action="store_true", help="VAR-3: structured formats instead of sentences")
    args = ap.parse_args()
    if args.formats:
        use_formats()
    self_check_only = args.self_check
    if not os.path.exists(STATE_TRACK):
        sys.exit(f"{STATE_TRACK} not found: cannot verify the Test templates")
    self_check()
    if self_check_only:
        return
    if args.registers != len(REGISTERS) and not args.dry_run:
        sys.exit("--registers is for --dry-run only")
    if args.dry_run and os.path.abspath(args.out_dir) == HERE:
        sys.exit("--dry-run needs an explicit --out-dir (it must never write the sealed wordings)")
    os.makedirs(args.out_dir, exist_ok=True)
    seal = os.path.join(args.out_dir, "wordings.sha256")
    if os.path.exists(seal) and not args.force:
        sys.exit(f"{seal} exists: refusing to rebuild sealed wordings (use --force)")
    _CWD = tempfile.mkdtemp(prefix="var2_claude_cwd_")  # empty: no repository instructions reach the writers or checkers
    try:
        report = {"dry_run": args.dry_run, "batches": [], "templates": []}
        seen = {et: set() for et in SLOTS}
        regs = REGISTERS[:args.registers]
        kept = run_round({et: regs for et in SLOTS}, args, seen, report, False)
        report["count_before_topup"] = {et: len(v) for et, v in kept.items()}
        short = [et for et in SLOTS if len(kept[et]) < MIN_PER_TYPE]
        report["topped_up"] = short
        if short:
            print(f"fewer than {MIN_PER_TYPE} survived for {short}: one top-up round with new registers", file=sys.stderr)
            more = run_round({et: TOPUP_REGISTERS for et in short}, args, seen, report, True)
            for et in short:
                kept[et] += more[et]
    finally:
        shutil.rmtree(_CWD, ignore_errors=True)
    out = {et: sorted(set(v)) for et, v in kept.items()}
    report["count"] = {et: len(v) for et, v in out.items()}
    rej = {}
    for w in report["templates"]:
        if not w["kept"]:
            for r in w["reasons"]:
                k = re.sub(r"\d+", "N", r.split(":")[0])
                rej[k] = rej.get(k, 0) + 1
    report["rejections_by_reason"] = rej
    data = (json.dumps({"move": out["move"], "discard": out["discard"]}, indent=1, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    with open(os.path.join(args.out_dir, "wordings.json"), "wb") as f:
        f.write(data)
    with open(seal, "w") as f:
        f.write(f"{digest}  wordings.json\n")
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(f"sealed move {len(out['move'])} discard {len(out['discard'])}, sha256 {digest}; rejections: {rej}")
    for et, v in out.items():
        if len(v) < MIN_PER_TYPE:
            print(f"WARNING: only {len(v)} {et} wordings after the top-up (< {MIN_PER_TYPE})", file=sys.stderr)


if __name__ == "__main__":
    main()
