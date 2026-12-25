#!/usr/bin/env python3
"""Continuously tail live task logs for EM-8 and Warlok episodic league into local modgrad-obs."""
import json
import os
import re
import time
import urllib.error
import urllib.request

URL = os.environ.get("MODGRAD_URL", "http://127.0.0.1:8790").rstrip("/")
POLL_S = float(os.environ.get("OBS_POLL_S", "5"))

EM8_LOG = os.environ.get(
    "EM8_LOG",
    "/home/alice/.gemini/antigravity-cli/brain/4d131451-0985-4289-a85d-3a4a20ab9150/.system_generated/tasks/task-8328.log",
)
WARLOK_LOG = os.environ.get(
    "WARLOK_LOG",
    "/home/alice/.gemini/antigravity-cli/brain/4d131451-0985-4289-a85d-3a4a20ab9150/.system_generated/tasks/task-8440.log",
)

# EM-8 regexes
RE_EM8_DAY = re.compile(
    r"^\s*\[(SINGLE-BANK-HARD|SINGLE-BANK-DUAL|ROUTED-BANKS-DUAL)\]\s+"
    r"day=(\d+)/(\d+)\s+live=(\d+)/(\d+)\s+NLL=([0-9.]+)\s+\(Δ=([+-]?[0-9.]+)\)\s+"
    r"(?:(?:λ|lam)=([0-9.]+)\s+)?(?:banks=(\d+)\s+)?rb=(\d+)"
)
RE_EM8_DAY_FLEX = re.compile(
    r"^\s*\[(SINGLE-BANK-HARD|SINGLE-BANK-DUAL|ROUTED-BANKS-DUAL)\]\s+day=(\d+)/(\d+)(.*)$"
)
RE_EM8_POST = re.compile(
    r"=>\s*\[(NO-SLEEP|POST [^\]]+)\]\s+"
    r"Early=([0-9.]+)/([0-9.]+)%\s+Mid=([0-9.]+)/([0-9.]+)%\s+Rec=([0-9.]+)/([0-9.]+)%\s+"
    r"All=([0-9.]+)/([0-9.]+)%\s+CTRL=([0-9.]+)/([0-9.]+)%\s+ΔNLL=([+-]?[0-9.]+)"
)
RE_EM8_BASE = re.compile(r"\[EM-8\] Base calib_NLL=([0-9.]+)")

# Warlok rsi_cmm_v4 regexes
RE_WL_BOOT = re.compile(r"\[BOOT\s+(\d+)/(\d+)\].*?CE=([0-9.]+)\s+ch=(\d+)")
RE_WL_ITER = re.compile(
    r"\[V4 G(\d+) it\s+(\d+)/(\d+)\]\s+trWR=([0-9.]+)%\s+K=(\d+)\s+P=(\d+).*?"
    r"vf=([0-9.]+)\s+jw=([0-9.]+)\s+H=([0-9.]+)\s+γ=([0-9.]+)"
    r"(?:.*?vsCh=([0-9.]+)%)?"
)
RE_WL_GATE = re.compile(
    r"\[V4-Cmm GATE G(\d+)\].*?WR=\s*([0-9.]+)%.*?"
    r"vsV3-gen13=\s*([0-9.]+)%.*?"
    r"vsBig160-v2=\s*([0-9.]+)%.*?"
    r"vsHard=\s*([0-9.]+)%"
)
RE_WL_PROMO = re.compile(r"PROMOTED\s*→\s*(\S+)\s*\|\s*Elo\s*([0-9.]+)\s*→\s*([0-9.]+)")
RE_WL_G0 = re.compile(
    r"Gen 0 Baseline: vsV3-gen13=([0-9.]+)% \| vsBig160-v2=([0-9.]+)% \| vsHard=([0-9.]+)% \| Est Elo=([0-9.]+)"
)

ARM_RUN_ID = {
    "SINGLE-BANK-HARD": "em8/single_hard",
    "SINGLE-BANK-DUAL": "em8/single_dual",
    "ROUTED-BANKS-DUAL": "em8/routed_dual",
    "NO-SLEEP": "em8/no_sleep",
}


def post_log(run_id: str, payload: dict) -> bool:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{URL}/api/v1/runs/{run_id}/log",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def arm_to_run(label: str) -> str:
    clean = label.replace("POST ", "").replace(", STORE DELETED", "").strip()
    return ARM_RUN_ID.get(clean, "em8/" + re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_"))


def main():
    sent_em8 = 0
    sent_wl = 0
    em8_base_nll = None
    last_wl_step = 0
    last_wl_gen = 0
    config_sent = set()

    while True:
        # 1. EM-8 log
        if os.path.exists(EM8_LOG):
            try:
                with open(EM8_LOG, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
                while sent_em8 < len(lines):
                    line = lines[sent_em8]
                    ok = True
                    mb = RE_EM8_BASE.search(line)
                    if mb:
                        em8_base_nll = float(mb.group(1))
                    m = RE_EM8_DAY_FLEX.match(line)
                    if m:
                        arm, day_s, _total_s, rest = m.groups()
                        day = int(day_s)
                        run_id = arm_to_run(arm)
                        row = {"step": day}
                        for key, pat in [
                            ("nll", r"NLL=([0-9.]+)"),
                            ("delta_nll", r"Δ=([+-]?[0-9.]+)"),
                            ("rollbacks", r"rb=(\d+)"),
                            ("lambda", r"(?:λ|lam)=([0-9.]+)"),
                            ("banks", r"banks=(\d+)"),
                        ]:
                            km = re.search(pat, rest)
                            if km:
                                row[key] = float(km.group(1))
                        if em8_base_nll is not None:
                            row["base_nll"] = em8_base_nll
                        payload = {"rows": [row]}
                        if run_id not in config_sent:
                            payload["config"] = {"model": "SmolLM3-3B", "arm": arm, "days": 30, "steps_per_day": 25}
                            config_sent.add(run_id)
                        ok = post_log(run_id, payload)
                    else:
                        mp = RE_EM8_POST.search(line)
                        if mp:
                            raw_lbl = mp.group(1)
                            run_id = arm_to_run(raw_lbl)
                            vals = [float(mp.group(i)) for i in range(2, 13)]
                            early_c, early_p, mid_c, mid_p, rec_c, rec_p, all_c, all_p, ctrl_c, ctrl_p, dnll = vals
                            cohort = [early_c, early_p, mid_c, mid_p, rec_c, rec_p, ctrl_c, ctrl_p]
                            summary = {
                                "early_cue": early_c,
                                "early_para": early_p,
                                "mid_cue": mid_c,
                                "mid_para": mid_p,
                                "rec_cue": rec_c,
                                "rec_para": rec_p,
                                "all_cue": all_c,
                                "all_para": all_p,
                                "ctrl_cue": ctrl_c,
                                "ctrl_para": ctrl_p,
                                "delta_nll": dnll,
                            }
                            row = {
                                "step": 30 if raw_lbl != "NO-SLEEP" else 0,
                                "delta_nll": dnll,
                                "all_cue": all_c,
                                "all_para": all_p,
                                "ctrl_cue": ctrl_c,
                                "ctrl_para": ctrl_p,
                                "cohort_acc": {"tensor": {"shape": [8], "data": cohort}},
                            }
                            if em8_base_nll is not None:
                                row["nll"] = em8_base_nll + dnll
                            ok = post_log(run_id, {"rows": [row], "summary": summary, "events": [line.strip()]})
                    if not ok:
                        break
                    sent_em8 += 1
            except OSError:
                pass

        # 2. Warlok episodic league log
        if os.path.exists(WARLOK_LOG):
            try:
                with open(WARLOK_LOG, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
                while sent_wl < len(lines):
                    line = lines[sent_wl]
                    ok = True
                    run_id = "warlok/v4_episodic"
                    cfg_extra = None
                    if run_id not in config_sent:
                        cfg_extra = {
                            "arch": "WLC8 v4 Cmm d=160 syn=4 loop=2 sand=true recall_k=2",
                            "params": 420541,
                            "teacher": "v4_cmm__gen07_elo2718",
                        }
                    mb = RE_WL_BOOT.search(line)
                    if mb:
                        it, _tot, ce, ch = int(mb.group(1)), int(mb.group(2)), float(mb.group(3)), int(mb.group(4))
                        last_wl_step = it
                        row = {"step": it, "boot_ce": ce, "chunks": ch}
                        payload = {"rows": [row]}
                        if cfg_extra:
                            payload["config"] = cfg_extra
                        ok = post_log(run_id, payload)
                        if ok and cfg_extra:
                            config_sent.add(run_id)
                    else:
                        mg0 = RE_WL_G0.search(line)
                        if mg0:
                            v3, v2, vh, elo = (float(mg0.group(i)) for i in range(1, 5))
                            row = {"step": 8, "vs_v3": v3, "vs_big160": v2, "vs_hard": vh, "elo": elo}
                            payload = {"rows": [row], "events": [f"Gen 0 baseline Elo {elo:.0f} (vsHard {vh:.1f}%)"]}
                            if cfg_extra:
                                payload["config"] = cfg_extra
                            ok = post_log(run_id, payload)
                            if ok and cfg_extra:
                                config_sent.add(run_id)
                        else:
                            mi = RE_WL_ITER.search(line)
                            if mi:
                                gen = int(mi.group(1))
                                it = int(mi.group(2))
                                step = 8 + (gen - 1) * 20 + it
                                last_wl_gen = gen
                                last_wl_step = step
                                tr_wr = float(mi.group(4))
                                kills = int(mi.group(5))
                                parries = int(mi.group(6))
                                vf = float(mi.group(7))
                                jw = float(mi.group(8))
                                ent = float(mi.group(9))
                                gam = float(mi.group(10))
                                row = {
                                    "step": step,
                                    "tr_wr": tr_wr,
                                    "kills": kills,
                                    "parries": parries,
                                    "vf_loss": vf,
                                    "jepa_loss": jw,
                                    "entropy": ent,
                                    "ltm_gamma": gam,
                                    "loss_components": {
                                        "tensor": {"shape": [4], "data": [vf, jw * 10.0, ent, 1.0 - tr_wr / 100.0]}
                                    },
                                }
                                if mi.group(11) is not None:
                                    row["vs_champ"] = float(mi.group(11))
                                payload = {"rows": [row]}
                                if cfg_extra:
                                    payload["config"] = cfg_extra
                                ok = post_log(run_id, payload)
                                if ok and cfg_extra:
                                    config_sent.add(run_id)
                            else:
                                mg = RE_WL_GATE.search(line)
                                if mg:
                                    gen = int(mg.group(1))
                                    gwr, v3, v2, vh = (float(mg.group(i)) for i in range(2, 6))
                                    step = 8 + gen * 20
                                    last_wl_gen = gen
                                    last_wl_step = step
                                    row = {"step": step, "gate_wr": gwr, "vs_v3": v3, "vs_big160": v2, "vs_hard": vh}
                                    ok = post_log(run_id, {"rows": [row], "events": [f"Gate G{gen:02}: WR={gwr:.1f}% vsHard={vh:.1f}%"]})
                                else:
                                    mp = RE_WL_PROMO.search(line)
                                    if mp:
                                        stem, old_e, new_e = mp.group(1), float(mp.group(2)), float(mp.group(3))
                                        step = last_wl_step if last_wl_step else 8 + last_wl_gen * 20
                                        ok = post_log(run_id, {
                                            "rows": [{"step": step, "elo": new_e}],
                                            "events": [f"PROMOTED {stem}: Elo {old_e:.0f} -> {new_e:.0f}"],
                                        })
                    if not ok:
                        break
                    sent_wl += 1
            except OSError:
                pass

        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
