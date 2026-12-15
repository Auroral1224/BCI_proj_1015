"""
Calibrate the hybrid controls for one operator.

turns_by "clench" (default since 12/11), about 2.5 min of on-screen prompts:
  relax 20 s -> clench once x5 -> clench twice x5 -> clench three times x5 -> hold 2 s x3
  -> talk / swallow 30 s
  sets clench_uv (between resting / talking EMG and the weakest clench) and
  clench_combo_gap_s (from the relax gaps inside the double / triple clenches).
turns_by "blink" (older mapping), about 2 min:
  relax 20 s -> clench x5 -> double blink x5 -> long blink (eyes shut ~1 s) x5 -> natural blinking 30 s
  sets clench_uv, blink_uv, combo_gap_s and long_blink_uv (12/15: the long blink replaced the
  triple blink; a profile that still maps "blink3" and not "blink_long" records triple blinks).
Analysis replays the online detector (final/hybrid.py) over the recording, then replays
again with the new values and reports hits / false triggers per phase.
turns_by "mixed" (12/15: clench / alpha = forward, clench x2 = right, blink x2 = left), about 4 min:
  relax 20 s -> clench x5 -> clench twice x5 -> double blink x5 -> eyes closed until the beep
  (3.5 s) x5 -> hold 2 s x3 -> natural blinking 30 s -> talk / swallow 30 s
  sets the clench values as "clench", the blink values as "blink", and alpha_ratio from the
  alpha ratio on O1 / O2 with eyes closed vs open.
The values are saved under "hybrid" in final/profiles/<subject>.json (SSVEP keys untouched).

  python -m final.hybrid_calibrate --subject alice                       # record + analyse
  python -m final.hybrid_calibrate --subject alice --recording final/recordings/alice_hybrid_....npz
  python -m final.hybrid_calibrate --subject test --mock-eeg --autostart --windowed
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.calibrate import epochs_of, load_recording  # noqa: E402
from final.config import RECORDING_DIR, load_profile, save_profile  # noqa: E402
from final.hybrid import LONG_PRE_S, LONG_SMOOTH_S, active_actions, replay, turns_by  # noqa: E402
from final.ssvep import alpha_ratio  # noqa: E402

DO_S = {"clench": 2.0, "blink2": 2.5, "blink3": 3.0, "blink_long": 3.0, "clench2": 3.0, "clench3": 4.0, "hold": 3.5,
        "alpha": 3.5}
PROMPT = {"clench": "CLENCH your jaw once (about 0.5 s)", "blink2": "Blink TWICE", "blink3": "Blink THREE times",
          "blink_long": "CLOSE your eyes for 1 second, then open",
          "alpha": "CLOSE your eyes, relax - open at the beep",
          "clench2": "Clench TWICE (short, quick)", "clench3": "Clench THREE times (short, quick)",
          "hold": "Clench and HOLD for 2 seconds"}
REST_S, RELAX_S, NATURAL_S, REPS = 2.0, 20.0, 30.0, 5
TALK_S, HOLD_REPS = 30.0, 3
NUMBERS = "1 2 3 4 5 6 7 8 9 10 ... (then swallow a few times)"
GAP_MIN_S, GAP_MAX_S = 0.6, 1.0     # clench_combo_gap_s limits (0.5 split doubles in the mock test, 12/11)
BLINK_FLOOR_UV = 50.0          # Fp1 background reaches ~45 uV (starter_car notes): never go below
BLINK_CANDIDATES = ("Fp1", "Fp2")   # frontal channels where blinks show as positive peaks
LONG_FLOOR_UV = 25.0           # eyes-shut threshold never below this (slow drift on Fp1)
ALPHA_MIN, ALPHA_MAX = 0.35, 0.9   # alpha_ratio limits


def is_blink_combo(lb: str) -> bool:
    """"blink2" / "blink3" (counted blinks), not "blink_long"."""
    return lb.startswith("blink") and lb[5:].isdigit()


def turn_kind(hp: dict) -> str:
    """Trial for the second blink turn: the long blink, unless the profile still maps blink x3 only."""
    acts = hp.get("actions", {})
    return "blink3" if acts.get("blink3") and not acts.get("blink_long") else "blink_long"


def build_plan(reps=REPS, by="clench", second="blink_long"):
    plan = [("relax", "", RELAX_S)]
    kinds = {"clench": ("clench", "clench2", "clench3"), "mixed": ("clench", "clench2", "blink2", "alpha")}.get(
        by, ("clench", "blink2", second))
    for kind in kinds:
        for _ in range(reps):
            plan += [("rest", "", REST_S), ("do", kind, DO_S[kind])]
    if by == "mixed":
        for _ in range(HOLD_REPS):
            plan += [("rest", "", REST_S), ("do", "hold", DO_S["hold"])]
        plan += [("rest", "", REST_S), ("natural", "", NATURAL_S), ("rest", "", REST_S), ("talk", "", TALK_S)]
    elif by == "clench":
        for _ in range(HOLD_REPS):
            plan += [("rest", "", REST_S), ("do", "hold", DO_S["hold"])]
        plan += [("rest", "", REST_S), ("talk", "", TALK_S)]
    else:
        plan += [("rest", "", REST_S), ("natural", "", NATURAL_S)]
    return plan


# ------------------------------------------------------------------ record
def record(args) -> Path:
    import pygame
    from final.eeg_source import EEGSource, now
    from final import stimulus as st

    by = args.turns_by
    second = turn_kind(load_profile(args.profile or args.subject)["hybrid"])
    plan = build_plan(args.reps, by, second)
    total = sum(d for *_, d in plan)
    print(f"[INFO] {len(plan)} phases, about {total / 60:.1f} min.")
    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    screen = st.open_window(args.windowed, "Hybrid calibration recording")
    w, h = screen.get_size()
    big, small = st.Text(max(22, h // 20), mono=False), st.Text(max(14, h // 48))
    rng = random.Random()
    started, aborted = args.autostart, False
    phase_i, phase_start, next_natural = -1, 0.0, 0.0
    t0 = time.perf_counter()
    if started:
        src.start_recording()
    path = None
    try:
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    aborted = True
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE and not started:
                    started = True
                    src.start_recording()
            if aborted:
                break
            t = time.perf_counter() - t0
            screen.fill(st.BLACK)
            if not started:
                big.draw(screen, "Press SPACE to start", (w // 2, h // 2), st.WHITE, "center")
                what = (f"relax, clench once / twice / three times x{args.reps}, hold x{HOLD_REPS}, talk"
                        if by == "clench" else
                        f"relax, clench once / twice, double blink, eyes closed x{args.reps}, hold x{HOLD_REPS}, "
                        "natural blinking, talk" if by == "mixed" else
                        f"relax, clench x{args.reps}, double / "
                        f"{'long' if second == 'blink_long' else 'triple'} blinks x{args.reps}, natural blinking")
                small.draw(screen, f"~{total / 60:.1f} min: {what}", (w // 2, h // 2 + 50), st.GREY, "midtop")
                st.focus_hint(screen)
                pygame.display.flip()
                continue
            if phase_i < 0 or t - phase_start >= plan[phase_i][2]:
                phase_i += 1
                if phase_i >= len(plan):
                    break
                phase_start = t
                kind, lb, _ = plan[phase_i]
                src.add_marker(f"{kind}:{lb}" if lb else kind, now())
                if kind == "do":
                    st.beep()
                elif plan[phase_i - 1][1] == "alpha":               # eyes closed: the beep says "open"
                    st.beep(1320.0)
                if args.mock_eeg:                                   # simulated operator
                    if kind == "do" and lb in ("clench2", "clench3"):
                        src.mock_clenches(int(lb[-1]), lead_s=rng.uniform(0.3, 0.6))
                    elif kind == "do" and lb == "hold":
                        src.mock_clench(dur_s=rng.uniform(1.9, 2.2), uv=rng.uniform(18, 30),
                                        lead_s=rng.uniform(0.3, 0.6))
                    elif kind == "do" and lb == "clench":
                        src.mock_clench(dur_s=rng.uniform(0.5, 0.9), uv=rng.uniform(18, 30),
                                        lead_s=rng.uniform(0.3, 0.6))
                    elif kind == "do" and lb == "alpha":
                        src.mock_eyes_shut(rng.uniform(2.6, 3.1), lead_s=rng.uniform(0.3, 0.5))
                    elif kind == "do" and lb == "blink_long":
                        src.mock_long_blink(rng.uniform(1.0, 1.4), lead_s=rng.uniform(0.3, 0.6))
                    elif kind == "do":
                        src.mock_blinks(int(lb[-1]), lead_s=rng.uniform(0.3, 0.6))
                    elif kind == "rest" and rng.random() < 0.3:
                        src.mock_blinks(1, lead_s=rng.uniform(0.1, 1.0))
                    next_natural = t + rng.uniform(0.5, 2.0)
            kind, lb, dur = plan[phase_i]
            if args.mock_eeg and kind == "natural" and t >= next_natural:
                src.mock_blinks(1)
                next_natural = t + rng.uniform(3.0, 4.5)
            if args.mock_eeg and kind == "talk" and t >= next_natural:     # talking / swallowing EMG bursts
                src.mock_clench(dur_s=rng.uniform(0.1, 0.25), uv=rng.uniform(3.0, 6.0))
                next_natural = t + rng.uniform(0.4, 1.5)
            remaining = dur - (t - phase_start)
            msg = {"relax": "Relax, eyes open, look at the centre (blink normally)",
                   "rest": "Rest", "natural": "Look at the screen, blink naturally",
                   "talk": "Read aloud: " + NUMBERS,
                   "do": PROMPT.get(lb, lb)}[kind]
            big.draw(screen, msg, (w // 2, h // 2), st.YELLOW if kind == "do" else st.WHITE, "center")
            small.draw(screen, f"{phase_i + 1}/{len(plan)}  {kind} {lb}  {remaining:4.1f}s", (10, h - 26), st.GREY)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        pygame.quit()
        if started:
            src.add_marker("end", now())
            out = RECORDING_DIR / f"{args.subject}_hybrid_{time.strftime('%Y%m%d_%H%M%S')}.npz"
            try:
                path = src.stop_recording(out, {"subject": args.subject, "kind": "hybrid", "reps": args.reps,
                                                "turns_by": by,
                                                "aborted": aborted, "mock": args.mock_eeg})
            except RuntimeError as e:
                print(f"[WARN] {e}")
        src.close()
    if path:
        print(f"[OK] Saved {path}")
    return path


# ----------------------------------------------------------------- analyse
def in_trial(sample, s, e, fs, tail_s=0.6):
    return s <= sample < e + int(tail_s * fs)


def held_level(x: np.ndarray, fs: int, s: int, e: int, hold_s: float) -> float:
    """Highest level of x (averaged over LONG_SMOOTH_S) held for hold_s within [s, e), measured
    from the median of the LONG_PRE_S before s - what LongBlink compares with its threshold."""
    pre = x[max(0, s - int(LONG_PRE_S * fs)):s]
    seg = x[s:min(e, x.size)]
    n_h, n_s = int(hold_s * fs), max(1, int(LONG_SMOOTH_S * fs))
    if pre.size == 0 or seg.size < n_h + n_s:
        return 0.0
    y = np.convolve(seg - float(np.median(pre)), np.ones(n_s) / n_s, mode="valid")
    return float(np.lib.stride_tricks.sliding_window_view(y, n_h).min(axis=1).max())


def blink_peaks_in(trials, pk_s, pk_h, fs):
    """Per blink trial the k highest peaks (k = blinks asked for); returns (blink heights, other heights)."""
    blink, other = [], []
    for lb, s, e in trials:
        m = np.array([in_trial(g, s, e, fs) for g in pk_s], dtype=bool) if pk_s.size else np.zeros(0, bool)
        if is_blink_combo(lb):
            hs = sorted(pk_h[m], reverse=True)
            blink += hs[:int(lb[-1])]
            other += hs[int(lb[-1]):]          # more peaks than blinks asked for
        elif lb not in ("blink_long", "alpha"):  # eye closures: judged by LongBlink / alpha, not by peaks
            other += list(pk_h[m])             # clench trials: no blink asked for
    return blink, other


def choose_blink_channel(data, fs, names, probe, trials, current):
    """
    Blink channel among Fp1 / Fp2 (dead ones skipped): the higher blink-peak / non-blink-peak
    ratio wins, where blink peaks = the k highest peaks in each k-blink trial and non-blink
    peaks = peaks in clench trials plus extra peaks in blink trials (90th percentile, floor =
    the probe threshold). Within 10% the current channel is kept. Returns (channel, rows).
    """
    rows = []
    for ch in BLINK_CANDIDATES:
        if ch not in names:
            continue
        x = data[names.index(ch)]
        if float(np.std(x - np.median(x))) < 0.05:
            rows.append({"channel": ch, "status": "DEAD/RAILED"})
            continue
        _, _, _, peaks = replay(data, fs, names, {**probe, "blink_channel": ch})
        pk_s = np.array([g for g, _ in peaks])
        pk_h = np.array([h for _, h in peaks])
        blink, other = blink_peaks_in(trials, pk_s, pk_h, fs)
        n_asked = sum(int(lb[-1]) for lb, _, _ in trials if is_blink_combo(lb))
        b = float(np.median(blink)) if blink else 0.0
        o = float(max(probe["blink_uv"], np.percentile(other, 90))) if other else float(probe["blink_uv"])
        rows.append({"channel": ch, "status": "ok", "blink_peaks": len(blink), "blinks_asked": n_asked,
                     "blink_median_uv": round(b, 1), "nonblink_p90_uv": round(o, 1), "ratio": round(b / o, 2)})
    ok = [r for r in rows if r["status"] == "ok" and r["blink_peaks"]]
    if not ok:
        return current, rows
    best = max(ok, key=lambda r: r["ratio"])
    cur = next((r for r in ok if r["channel"] == current), None)
    if cur and best["ratio"] < 1.1 * cur["ratio"]:
        best = cur
    return best["channel"], rows


def clench_runs(ends: np.ndarray, envs: np.ndarray, thr: float, fs: int, release_s: float):
    """(start, drop) sample of each stretch with the EMG level >= thr; dips shorter than release_s
    are bridged (as the online detector does)."""
    runs = []
    above = envs >= thr
    i = 0
    while i < len(above):
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(above) and above[j + 1]:
            j += 1
        if runs and ends[i] - runs[-1][1] < release_s * fs:
            runs[-1] = (runs[-1][0], int(ends[j]))
        else:
            runs.append((int(ends[i]), int(ends[j])))
        i = j + 1
    return runs


def analyse_clench(path: Path, prof: dict, by: str = "clench", check: bool = True):
    """turns_by "clench": clench_uv and clench_combo_gap_s, then a replay check (see module doc).
    Also works on an older blink-plan recording (only its single-clench trials are checked)."""
    rec = load_recording(path)
    fs, data, names = rec["fs"], rec["data"].astype(np.float64), rec["ch_names"]
    eps = epochs_of(rec)
    trials = [(lb, s, e) for kind, lb, s, e in eps if kind == "do"]
    quiet = [(kind, s, e) for kind, lb, s, e in eps if kind in ("relax", "natural", "rest", "talk")]
    hp0 = {**prof["hybrid"], "turns_by": by}
    probe = {**hp0, "clench_uv": 1e9}
    _, ends, envs, _ = replay(data, fs, names, probe)

    def env_in(s, e):
        return envs[(ends >= s) & (ends < e)]

    # 1. threshold: above resting AND talking / swallowing EMG, below the weakest clench
    relax = np.concatenate([env_in(s, e) for kind, s, e in quiet if kind in ("relax", "natural")] or [envs])
    talk = np.concatenate([env_in(s, e) for kind, s, e in quiet if kind == "talk"] or [np.zeros(0)])
    relax_hi = float(np.percentile(relax, 99.5))
    talk_hi = float(np.percentile(talk, 99.5)) if talk.size else float("nan")
    noise_hi = max(relax_hi, talk_hi) if talk.size else relax_hi
    kinds = ("clench", "clench2", "clench3", "hold")
    clench_lv = [float(np.percentile(env_in(s, e + int(0.5 * fs)), 85)) for lb, s, e in trials if lb in kinds]
    clench_lo = float(np.min(clench_lv)) if clench_lv else float("nan")
    print("\n[1] Jaw clench (EMG level = 2nd-largest channel RMS, 30-200 Hz)")
    print(f"  relax 99.5%: {relax_hi:.1f} uV" + (f";  talk / swallow 99.5%: {talk_hi:.1f} uV" if talk.size else
                                                 "  (no talk phase in this recording)"))
    print("  clench trials (85th pct): " + ", ".join(f"{v:.1f}" for v in clench_lv) + " uV")
    if clench_lv and clench_lo > 1.5 * noise_hi:
        clench_uv = float(np.sqrt(noise_hi * clench_lo))          # geometric midpoint
    else:
        clench_uv = float(max(1.3 * noise_hi, (noise_hi + clench_lo) / 2 if clench_lv else 1.3 * noise_hi))
        print("  [WARN] Weakest clench is not clearly above rest / talking: clench harder, check electrode contact.")
    print(f"  -> clench_uv {clench_uv:.1f} uV")

    # 2. clench lengths and the relax gaps inside double / triple clenches
    runs = clench_runs(ends, envs, clench_uv, fs, hp0["clench_release_s"])
    tail = int(1.0 * fs)

    def runs_in(s, e):
        return [(a, b) for a, b in runs if s <= a < e + tail and (b - a) >= hp0["clench_min_s"] * fs]

    single_d = [(b - a) / fs for lb, s, e in trials if lb == "clench" for a, b in runs_in(s, e)]
    hold_d = [max(((b - a) / fs for a, b in runs_in(s, e)), default=0.0) for lb, s, e in trials if lb == "hold"]
    gaps, counted = [], {}
    for lb, s, e in trials:
        if lb in ("clench2", "clench3"):
            rr = runs_in(s, e)
            counted.setdefault(lb, []).append(len(rr))
            gaps += [(c[0] - p[1]) / fs for p, c in zip(rr, rr[1:])]
    hold_s = float(hp0.get("pause_hold_s") or 0.0)
    print("\n[2] Clench lengths and combo gaps (above clench_uv)")
    if single_d:
        print(f"  single clench: median {np.median(single_d):.2f} s, max {max(single_d):.2f} s")
        if hold_s and max(single_d) >= 0.8 * hold_s:
            print(f"  [WARN] A single clench lasted {max(single_d):.2f} s, close to the pause hold ({hold_s:g} s): "
                  "clench shorter.")
    if hold_d:
        print("  holds: " + ", ".join(f"{d:.2f}" for d in hold_d) + f" s (pause needs >= {hold_s:g} s)")
    for lb, c in counted.items():
        print(f"  {lb}: clenches found per trial {c}")
    if gaps:
        combo_gap = float(np.clip(1.3 * max(gaps), GAP_MIN_S, GAP_MAX_S))
        print(f"  relax gaps inside combos: median {np.median(gaps):.2f} s, max {max(gaps):.2f} s "
              f"-> clench_combo_gap_s {combo_gap:.2f} (1.3 x max, limits {GAP_MIN_S}-{GAP_MAX_S} s)")
    else:
        combo_gap = float(hp0.get("clench_combo_gap_s", 0.8))
        print(f"  no double / triple clenches in this recording - keeping clench_combo_gap_s {combo_gap:.2f}")

    # 3. validate: replay with the new values
    hp = {**hp0, "clench_uv": round(clench_uv, 2), "clench_combo_gap_s": round(combo_gap, 2)}
    part = {"relax_uv": relax_hi, "talk_uv": talk_hi if talk.size else None, "clench_levels": clench_lv,
            "single_clench_s": single_d, "hold_s": hold_d, "clench_combo_gaps": gaps}
    if not check:
        return hp, part
    events, *_ = replay(data, fs, names, hp)
    acts = active_actions(hp)
    acting = [(ev, x) for ev, x in events if acts.get(ev) or ev == "clench_hold"]
    t_tail = combo_gap + 1.0
    print("\n[3] Check (replaying the online detector with these values)")
    res = {}
    for kind in ("clench", "clench2", "clench3", "hold"):
        tr = [(s, e) for lb, s, e in trials if lb == kind]
        if not tr:
            continue
        want = "clench_hold" if kind == "hold" else kind
        got = [[ev for ev, x in acting if in_trial(x, s, e, fs, t_tail)] for s, e in tr]
        hit = sum(1 for g in got if want in g)
        wrong = sum(1 for g in got for ev in g if ev != want)
        res[kind] = {"trials": len(tr), "hit": hit, "wrong": wrong, "events": got}
        label = "pause" if kind == "hold" else (acts.get(kind, "-") or "-")
        print(f"  {kind:>7} -> {label:>7}: {hit}/{len(tr)} detected, {wrong} wrong"
              + (f"  {[g for g in got if g != [want]]}" if wrong or hit < len(tr) else ""))
    in_trials = lambda x: any(in_trial(x, s, e, fs, t_tail) for _, s, e in trials)  # noqa: E731
    false = [(ev, x) for ev, x in acting if not in_trials(x)]
    quiet_s = sum(e - s for _, s, e in quiet) / fs
    res["false"] = {"count": len(false), "seconds": quiet_s, "events": [ev for ev, _ in false]}
    print(f"  false commands outside the trials (relax / rest / talk, {quiet_s:.0f} s): {len(false)}"
          + (f" {[ev for ev, _ in false]}" if false else ""))
    ok = all(r["hit"] >= r["trials"] - 1 and r["wrong"] <= 1 for k, r in res.items() if k != "false") \
        and not false and res.get("clench", {}).get("hit") == res.get("clench", {}).get("trials") \
        and all(r["hit"] == r["trials"] for k, r in res.items() if k == "hold")
    print("  [OK] Usable." if ok else "  [WARN] Not reliable yet: redo the recording (clench firmer, short and "
                                      "clear; pause 1 s between commands), or check electrode contact.")
    return hp, {"recording": path.name, "turns_by": "clench", "relax_uv": relax_hi,
                "talk_uv": talk_hi if talk.size else None, "clench_levels": clench_lv,
                "single_clench_s": single_d, "hold_s": hold_d, "combo_gaps": gaps, "hybrid": hp,
                "check": res, "ok": ok}


def analyse(path: Path, prof: dict, auto_blink=True, by=None):
    """Dispatch on turns_by (argument, else the profile's)."""
    by = by or turns_by(prof["hybrid"])
    if by == "clench":
        return analyse_clench(path, prof)
    if by == "mixed":
        return analyse_mixed(path, prof, auto_blink)
    hp, rep = analyse_blink(path, {**prof, "hybrid": {**prof["hybrid"], "turns_by": "blink"}}, auto_blink)
    return hp, rep


def alpha_windows(data, fs, rows, spans, skip_s=0.0, win_s=1.0, step_s=0.25):
    """alpha_ratio over win_s windows (step_s apart) inside each (s, e), from s + skip_s."""
    out, w = [], int(win_s * fs)
    for s, e in spans:
        for a in range(s + int(skip_s * fs), e - w + 1, int(step_s * fs)):
            out.append(alpha_ratio(data[rows, a:a + w], fs))
    return np.array(out)


def analyse_mixed(path: Path, prof: dict, auto_blink=True):
    """turns_by "mixed": clench values as analyse_clench, blink values as analyse_blink, alpha_ratio
    from eyes-closed trials vs eyes open, then one replay check of the mixed mapping."""
    print("\n=== clench part ===")
    hp_c, part_c = analyse_clench(path, prof, by="mixed", check=False)
    print("\n=== blink part ===")
    hp_b, part_b = analyse_blink(path, {**prof, "hybrid": {**hp_c, "turns_by": "blink"}}, auto_blink, check=False)
    hp = {**hp_c, **{k: hp_b[k] for k in ("blink_channel", "blink_uv", "combo_gap_s", "long_blink_uv") if k in hp_b},
          "turns_by": "mixed"}
    rec = load_recording(path)
    fs, data, names = rec["fs"], rec["data"].astype(np.float64), rec["ch_names"]
    eps = epochs_of(rec)
    trials = [(lb, s, e) for kind, lb, s, e in eps if kind == "do"]
    quiet = [(kind, s, e) for kind, lb, s, e in eps if kind in ("relax", "natural", "rest", "talk")]

    # 4. alpha: eyes closed (from 1.5 s into the trial: read the prompt, close, alpha rises) vs eyes open
    #    (relax, natural blinking, talking)
    rows = [names.index(c) for c in hp.get("alpha_channels", ("O1", "O2"))
            if c in names and float(np.std(data[names.index(c)] - np.median(data[names.index(c)]))) > 0.05]
    print(f"\n[4] Alpha (8-13 Hz / 4-30 Hz power, 1 s windows) on {[names[r] for r in rows]}")
    closed = alpha_windows(data, fs, rows, [(s, e) for lb, s, e in trials if lb == "alpha"], skip_s=1.5) \
        if rows else np.zeros(0)
    opened = alpha_windows(data, fs, rows, [(s, e) for kind, s, e in quiet if kind != "rest"]) \
        if rows else np.zeros(0)
    alpha_res = {}
    if closed.size and opened.size:
        lo, hi = float(np.percentile(closed, 20)), float(np.percentile(opened, 99))
        if lo > hi:
            thr = (lo + hi) / 2
        else:
            thr = 1.05 * hi
            print("  [WARN] Eyes-closed alpha is not clearly above eyes-open alpha: alpha FORWARD will be "
                  "rare or never. Relax with the eyes closed, check O1 / O2 contact.")
        thr = float(np.clip(thr, ALPHA_MIN, ALPHA_MAX))
        print(f"  eyes closed: median {np.median(closed):.2f}, 20% {lo:.2f};  eyes open: median "
              f"{np.median(opened):.2f}, 99% {hi:.2f}  -> alpha_ratio {thr:.2f}")
        hp["alpha_ratio"] = round(thr, 3)
        alpha_res = {"closed_median": float(np.median(closed)), "closed_p20": lo,
                     "open_median": float(np.median(opened)), "open_p99": hi, "alpha_ratio": thr}
    else:
        print(f"  [WARN] No eyes-closed trials or no usable O1 / O2 - keeping alpha_ratio {hp.get('alpha_ratio')}")

    # 5. check: replay the mixed mapping
    events, *_ = replay(data, fs, names, hp)
    acts = active_actions(hp)
    acting = [(ev, x) for ev, x in events if acts.get(ev) or ev == "clench_hold"]
    t_tail = float(hp.get("clench_combo_gap_s", 0.8)) + 1.0
    print("\n[5] Check (replaying the online detector, mixed mapping)")
    res = {}
    for kind in ("clench", "clench2", "blink2", "alpha", "hold"):
        tr = [(s, e) for lb, s, e in trials if lb == kind]
        if not tr:
            continue
        want = "clench_hold" if kind == "hold" else kind
        got = [[ev for ev, x in acting if in_trial(x, s, e, fs, t_tail)] for s, e in tr]
        hit = sum(1 for g in got if want in g)
        wrong = sum(1 for g in got for ev in g if ev != want)
        res[kind] = {"trials": len(tr), "hit": hit, "wrong": wrong, "events": got}
        label = "pause" if kind == "hold" else (acts.get(kind, "-") or "-")
        print(f"  {kind:>7} -> {label:>7}: {hit}/{len(tr)} detected, {wrong} wrong"
              + (f"  {[g for g in got if g != [want]]}" if wrong or hit < len(tr) else ""))
    in_trials = lambda x: any(in_trial(x, s, e, fs, t_tail) for _, s, e in trials)  # noqa: E731
    false = [(ev, x) for ev, x in acting if not in_trials(x)]
    quiet_s = sum(e - s for _, s, e in quiet) / fs
    res["false"] = {"count": len(false), "seconds": quiet_s, "events": [ev for ev, _ in false]}
    print(f"  false commands outside the trials (relax / rest / natural blinking / talk, {quiet_s:.0f} s): "
          f"{len(false)}" + (f" {[ev for ev, _ in false]}" if false else ""))
    ok = all(r["hit"] >= r["trials"] - 1 and r["wrong"] <= 1 for k, r in res.items() if k != "false") \
        and not false and res.get("clench", {}).get("hit") == res.get("clench", {}).get("trials") \
        and all(r["hit"] == r["trials"] for k, r in res.items() if k == "hold")
    print("  [OK] Usable." if ok else "  [WARN] Not reliable yet: see the lines above (clench firmer, blink "
                                      "clearly, keep the eyes closed and relaxed until the beep).")
    return hp, {"recording": path.name, "turns_by": "mixed", **part_c, **part_b, "alpha": alpha_res,
                "hybrid": hp, "check": res, "ok": ok}


def analyse_blink(path: Path, prof: dict, auto_blink=True, check: bool = True):
    rec = load_recording(path)
    fs, data, names = rec["fs"], rec["data"].astype(np.float64), rec["ch_names"]
    eps = epochs_of(rec)
    trials = [(lb, s, e) for kind, lb, s, e in eps if kind == "do"]
    quiet = [(kind, s, e) for kind, lb, s, e in eps if kind in ("relax", "natural", "rest")]
    hp0 = dict(prof["hybrid"])
    probe = {**hp0, "clench_uv": 1e9, "blink_uv": 30.0, "blink_guard_level": 1e9, "long_blink_uv": 1e9}

    # 0. blink channel: Fp1 or Fp2, whichever separates blinks from everything else better
    blink_rows = []
    if auto_blink:
        chosen, blink_rows = choose_blink_channel(data, fs, names, probe, trials, hp0["blink_channel"])
        print("\n[0] Blink channel (k highest peaks per k-blink trial vs other peaks, low-passed)")
        for r in blink_rows:
            if r["status"] != "ok":
                print(f"  {r['channel']:>4}: {r['status']}")
            else:
                print(f"  {r['channel']:>4}: {r['blink_peaks']}/{r['blinks_asked']} blink peaks, median "
                      f"{r['blink_median_uv']:.0f} uV; non-blink peaks 90% {r['nonblink_p90_uv']:.0f} uV "
                      f"-> ratio {r['ratio']:.2f}")
        if chosen != hp0["blink_channel"]:
            print(f"  -> {chosen} (was {hp0['blink_channel']})")
        else:
            print(f"  -> {chosen}")
        hp0["blink_channel"] = chosen
    if hp0["blink_channel"] not in names:
        raise SystemExit(f"Blink channel {hp0['blink_channel']} not in the recording {names}")

    # 1. probe: EMG level everywhere, every blink-like peak (low threshold, no EMG guard)
    probe["blink_channel"] = hp0["blink_channel"]
    _, ends, envs, peaks = replay(data, fs, names, probe)
    pk_s = np.array([g for g, _ in peaks])
    pk_h = np.array([h for _, h in peaks])

    def env_in(s, e):
        return envs[(ends >= s) & (ends < e)]

    noise = np.concatenate([env_in(s, e) for kind, s, e in quiet if kind != "rest"] or [envs])
    noise_hi = float(np.percentile(noise, 99.5))
    clench_lv = [float(np.percentile(env_in(s, e + int(0.5 * fs)), 85)) for lb, s, e in trials if lb == "clench"]
    clench_lo = float(np.min(clench_lv)) if clench_lv else float("nan")
    print("\n[1] Jaw clench (EMG level = 2nd-largest channel RMS, 30-200 Hz)")
    print(f"  resting level: median {np.median(noise):.1f} uV, 99.5% {noise_hi:.1f} uV")
    print("  clench trials (85th pct): " + ", ".join(f"{v:.1f}" for v in clench_lv) + " uV")
    if clench_lv and clench_lo > 1.5 * noise_hi:
        clench_uv = float(np.sqrt(noise_hi * clench_lo))          # geometric midpoint
    else:
        clench_uv = float(max(1.3 * noise_hi, (noise_hi + clench_lo) / 2 if clench_lv else 1.3 * noise_hi))
        print("  [WARN] Weakest clench is not clearly above rest: clench harder, check Fp1/Fz contact.")
    print(f"  -> clench_uv {clench_uv:.1f} uV")

    # 2. blinks: top-k peaks inside each double / triple trial
    heights, gaps = [], []
    for lb, s, e in trials:
        if not is_blink_combo(lb):
            continue
        k = int(lb[-1])
        m = np.array([in_trial(g, s, e, fs) for g in pk_s], dtype=bool) if pk_s.size else np.zeros(0, bool)
        top = sorted(sorted(zip(pk_h[m], pk_s[m]), reverse=True)[:k], key=lambda x: x[1])
        heights += [h for h, _ in top]
        gaps += [(b[1] - a[1]) / fs for a, b in zip(top, top[1:])]
    print("\n[2] Blinks (peak height on low-passed Fp1, as the online detector measures it)")
    if heights:
        hs = np.array(heights)
        blink_uv = float(max(BLINK_FLOOR_UV, min(0.6 * np.median(hs), 0.85 * np.percentile(hs, 10))))
        print(f"  {len(hs)} blink peaks: median {np.median(hs):.0f}, 10% {np.percentile(hs, 10):.0f} uV "
              f"-> blink_uv {blink_uv:.0f}")
    else:
        blink_uv = hp0["blink_uv"]
        print("  [WARN] No blinks found in the blink trials - keeping blink_uv", blink_uv)
    if gaps:
        combo_gap = float(np.clip(max(gaps) + 0.25, 0.6, 1.0))
        print(f"  gaps inside combos: median {np.median(gaps):.2f} s, max {max(gaps):.2f} s "
              f"-> combo_gap_s {combo_gap:.2f}")
    else:
        combo_gap = hp0["combo_gap_s"]

    # 2b. long blinks: the highest level held for long_blink_s in each eyes-shut trial
    long_s = float(hp0.get("long_blink_s", 0.8))
    x = hp0.get("blink_polarity", 1) * data[names.index(hp0["blink_channel"])]
    sustained = lambda s, e: held_level(x, fs, s, e, long_s)           # noqa: E731
    long_lv = [sustained(s, e + int(0.6 * fs)) for lb, s, e in trials if lb == "blink_long"]
    chunk = int(3.0 * fs)
    calm = [sustained(a, a + chunk) for kind, s, e in quiet if kind != "rest"
            for a in range(s, e - chunk + 1, chunk)] + \
           [sustained(s, e + int(0.6 * fs)) for lb, s, e in trials if is_blink_combo(lb)]
    calm_hi = float(np.percentile(calm, 99)) if calm else 0.0
    long_uv = hp0.get("long_blink_uv")
    if long_lv:
        lo = float(np.percentile(long_lv, 10))
        long_uv = float(max(LONG_FLOOR_UV, 1.3 * calm_hi, min(0.5 * blink_uv, 0.6 * lo)))
        print(f"\n[2b] Long blinks (level held {long_s:g} s on {hp0['blink_channel']}, vs the 0.5 s before)")
        print("  eyes-shut trials: " + ", ".join(f"{v:.0f}" for v in long_lv) + " uV; "
              f"relax / natural blinking / double blinks 99%: {calm_hi:.0f} uV -> long_blink_uv {long_uv:.0f}")
        if lo < 1.3 * long_uv:
            print("  [WARN] Some closures are barely above the threshold: shut the eyes fully for a full second.")

    # 3. validate: replay with the new values
    hp = {**hp0, "clench_uv": round(clench_uv, 2), "blink_uv": round(blink_uv, 1), "combo_gap_s": round(combo_gap, 2)}
    if long_uv is not None:
        hp["long_blink_uv"] = round(float(long_uv), 1)
    if not check:
        return hp, {"blink_channel_search": blink_rows, "blink_heights": heights, "combo_gaps": gaps,
                    "long_levels": long_lv, "long_calm_uv": calm_hi}
    events, *_ = replay(data, fs, names, hp)
    acting = [(ev, s) for ev, s in events if active_actions(hp).get(ev)]
    print("\n[3] Check (replaying the online detector with these values)")
    res = {}
    for kind in ("clench", "blink2", "blink3", "blink_long"):
        tr = [(s, e) for lb, s, e in trials if lb == kind]
        if not tr:
            continue
        hit = sum(1 for s, e in tr if any(ev == kind and in_trial(x, s, e, fs) for ev, x in acting))
        wrong = sum(1 for s, e in tr for ev, x in acting if ev != kind and in_trial(x, s, e, fs))
        res[kind] = {"trials": len(tr), "hit": hit, "wrong": wrong}
        print(f"  {kind:>7} -> {hp['actions'].get(kind, '-') or '-':>7}: {hit}/{len(tr)} detected, {wrong} wrong")
    in_trials = lambda x: any(in_trial(x, s, e, fs) for _, s, e in trials)  # noqa: E731
    false = [(ev, x) for ev, x in acting if not in_trials(x)]
    quiet_s = sum(e - s for _, s, e in quiet) / fs
    res["false"] = {"count": len(false), "seconds": quiet_s, "events": [ev for ev, _ in false]}
    print(f"  false commands outside the trials (relax / rest / natural blinking, {quiet_s:.0f} s): {len(false)}"
          + (f" {[ev for ev, _ in false]}" if false else ""))
    ok = all(r["hit"] >= r["trials"] - 1 and r["wrong"] <= 1 for k, r in res.items() if k != "false") \
        and not false and res["clench"]["hit"] == res["clench"]["trials"]
    print("  [OK] Usable." if ok else "  [WARN] Not reliable yet: redo the recording (clench firmer, blink clearly), "
                                      "or check Fp1 contact.")
    return hp, {"recording": path.name, "blink_channel_search": blink_rows,
                "noise_uv": noise_hi, "clench_levels": clench_lv, "blink_heights": heights,
                "long_levels": long_lv, "long_calm_uv": calm_hi,
                "combo_gaps": gaps, "hybrid": hp, "check": res, "ok": ok}


def main():
    p = argparse.ArgumentParser(description="Record + calibrate the hybrid (clench / blink) controls")
    p.add_argument("--subject", required=True)
    p.add_argument("--profile", default=None, help="Base profile (default: the subject's); its SSVEP keys are kept")
    p.add_argument("--recording", default=None, help="Analyse this recording instead of recording a new one")
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--stream", default=None)
    p.add_argument("--mock-eeg", action="store_true")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--autostart", action="store_true")
    p.add_argument("--auto-blink-channel", action=argparse.BooleanOptionalAction, default=True,
                   help="Pick Fp1 or Fp2 for blinks, whichever separates them better (default on)")
    p.add_argument("--turns-by", choices=("clench", "blink", "mixed"), default=None,
                   help="clench = clench combos turn (default), blink = blink combos turn (default: the profile's)")
    p.add_argument("--no-save", action="store_true", help="Print only; write no report and no profile")
    args = p.parse_args()

    prof = load_profile(args.profile or args.subject)
    args.turns_by = args.turns_by or turns_by(prof["hybrid"])
    print(f"[INFO] turns by {args.turns_by}")
    path = Path(args.recording) if args.recording else record(args)
    if not path:
        raise SystemExit("Nothing recorded.")
    hp, report = analyse(path, prof, args.auto_blink_channel, args.turns_by)
    if args.no_save:
        print("\n[INFO] --no-save: nothing written.")
        return
    rep_path = path.with_name(path.stem + "_calib.json")
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    prof["hybrid"] = hp
    prof["name"] = args.subject
    print(f"\n[OK] Report: {rep_path}")
    print(f"[OK] Profile saved: {save_profile(prof, args.subject)}")
    print(f"     Drive: python -m final.hybrid_car --profile {args.subject}")


if __name__ == "__main__":
    main()
