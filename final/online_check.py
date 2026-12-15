"""
Online accuracy check with real EEG: on-screen prompts + automatic scoring.

The same controllers and profiles as the car programs (ssvep_car.Controller /
hybrid.HybridController) run live; the screen tells the operator what to do and
every step the controller decides is compared with the prompt. No car commands
are sent (the step timing - busy, settle, refractory - is the same as driving).

  SSVEP : look at LEFT / FORWARD / RIGHT (red frame) x N, 8 s each, random order;
          look at the centre + 30 s x 2; eyes closed 10 s (beep = open).
  hybrid: clench once / twice / three times x N (profile turns_by "clench", default) or
          clench / blink twice / long blink (turns_by "blink"; blink three times if the profile
          still maps "blink3" only), 5 s each; relax 30 s;
          read numbers aloud 15 s; swallow 3 times; turn the head 10 s.
          (--turns ssvep: clench, look LEFT, look RIGHT.)
  2 s pause between prompts; SPACE starts, ESC aborts (what was done is scored and saved).

  python -m final.online_check --mode ssvep --profile alice
  python -m final.online_check --mode hybrid --profile alice
  python -m final.online_check --mode ssvep --profile mockbase3 --mock-eeg --mock-car --windowed --autostart

Output (final/logs/check_<subject>_<mode>_<time>.json / .csv) per prompt type:
correct / wrong steps (and what they were), hit rate (prompts with >= 1 correct
step), latency from prompt to the first correct step; false triggers per minute
in the no-command parts; confusion matrix (prompt x output); one-line verdict.
Raw EEG + prompt markers: final/recordings/check_<subject>_<mode>_<time>.npz
(record_session format: `python -m final.calibrate <file> --no-save` reads it).
With --mock-eeg the simulated operator follows the prompts (program test only).
"""

import argparse
import collections
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import CarController  # noqa: E402
from final.car_driver import StepDriver  # noqa: E402
from final.config import LOG_DIR, RECORDING_DIR, load_profile, ordered_freqs  # noqa: E402
from final.eeg_source import EEGSource, now  # noqa: E402
from final.hybrid import HybridController, active_actions, turns_by  # noqa: E402
from final.ssvep_car import Controller  # noqa: E402
from final import stimulus as st  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# "Can drive" criteria for 12/8 (LAB_SOP.md); adjust after real data
CRITERIA = {"hit_rate": 0.80, "wrong_ratio": 0.10, "idle_fp_per_min": 1.0, "latency_s": 4.0}
QUIET_S = {"idle": 30.0, "eyes_closed": 10.0, "relax": 30.0, "talk": 15.0, "swallow": 12.0, "head": 10.0}
EYES_OPEN_S = 3.0
NUMBERS = "3 8 1 5 9 2 7 4 6 0 5 3 8 2 9 1 7 6"

PROMPT = {"left": "Look at LEFT", "forward": "Look at FORWARD", "right": "Look at RIGHT",
          "idle": "Look at the centre +", "eyes_closed": "CLOSE your eyes - open them at the beep",
          "eyes_open": "Eyes open, look at the centre +", "pause": "Rest - look at the centre +",
          "clench": "CLENCH your jaw once", "blink2": "Blink TWICE", "blink3": "Blink THREE times",
          "blink_long": "CLOSE your eyes for 1 second, then open",
          "alpha": "CLOSE your eyes, relax - open at the beep",
          "clench2": "CLENCH TWICE (short, quick)", "clench3": "CLENCH THREE times (short, quick)",
          "look_left": "Look at LEFT", "look_right": "Look at RIGHT",
          "relax": "Relax, look at the centre, blink naturally", "talk": "Read aloud: " + NUMBERS,
          "swallow": "Swallow 3 times (slowly)", "head": "Turn your head slowly left and right"}
TITLE = {"idle": "centre", "eyes_closed": "eyes closed", "relax": "relax", "talk": "talking",
         "swallow": "swallowing", "head": "head turns"}
TITLE_ZH = {"idle": "中央", "eyes_closed": "閉眼", "relax": "放鬆", "talk": "說話", "swallow": "吞嚥", "head": "轉頭"}


# ------------------------------------------------------------------- plan
COMMANDS = ("clench", "clench2", "clench3", "blink2", "blink3", "blink_long", "alpha")


def build_plan(mode, labels, reps, trial_s, pause_s, turns="blink", seed=None, by="blink", second="blink_long"):
    """[(kind, seconds)]; kinds are PROMPT keys. Pauses between all prompts."""
    rng = random.Random(seed)
    if mode == "ssvep":
        trials = [(lb, trial_s) for lb in labels for _ in range(reps)]
        rng.shuffle(trials)
        k = len(trials)
        body = trials[:k // 3] + [("idle", QUIET_S["idle"])] + trials[k // 3:2 * k // 3] + \
            [("idle", QUIET_S["idle"])] + trials[2 * k // 3:] + [("eyes_closed", QUIET_S["eyes_closed"])]
    else:
        kinds = ("clench", "look_left", "look_right") if turns == "ssvep" else \
            {"clench": ("clench", "clench2", "clench3"),
             "mixed": ("clench", "clench2", "blink2", "alpha")}.get(by, ("clench", "blink2", second))
        trials = [(kd, trial_s) for kd in kinds for _ in range(reps)]
        rng.shuffle(trials)
        k = len(trials)
        body = [("relax", QUIET_S["relax"])] + trials[:k // 2] + [("talk", QUIET_S["talk"]),
                                                                  ("swallow", QUIET_S["swallow"])] + \
            trials[k // 2:] + [("head", QUIET_S["head"])]
    plan = []
    for kind, dur in body:
        plan += [("pause", pause_s), (kind, dur)]
        if kind == "eyes_closed":
            plan.append(("eyes_open", EYES_OPEN_S))
    return plan


def expected_label(kind, mode, actions):
    """Step the prompt asks for ('' = no step wanted, None = not scored on its own)."""
    if kind in ("pause", "eyes_open"):
        return None
    if mode == "ssvep":
        return kind if kind in ("left", "forward", "right") else ""
    if kind.startswith("look_"):
        return kind[5:]
    return actions.get(kind, "") if kind in COMMANDS else ""


def marker_of(kind, mode):
    """record_session / hybrid_calibrate marker names, so the recording can be re-analysed."""
    if mode == "ssvep":
        return {"eyes_closed": "eyes_closed", "eyes_open": "eyes_open", "pause": "pause"}.get(kind, f"stim:{kind}")
    if kind in COMMANDS:
        return f"do:{kind}"
    if kind.startswith("look_"):
        return f"stim:{kind[5:]}"
    return "rest" if kind == "pause" else kind


# ---------------------------------------------------------------- scoring
def score(segments, steps, mode, window_s, outputs):
    """
    segments: [{"kind", "expected", "t0", "t1"}] in order; steps: [(time, label)] executed.
    A step belongs to the prompt shown when it was executed. Hybrid: a step during the pause
    after a prompt counts for that prompt (a blink combo is only closed ~0.8 s after the
    last blink). SSVEP: pause steps are reported as their own row.
    """
    for s in segments:
        s["steps"] = []
    for t, lb in steps:
        i = next((k for k, s in enumerate(segments) if s["t0"] <= t < s["t1"]), None)
        if i is None:
            continue
        if mode == "hybrid":
            while i > 0 and segments[i]["expected"] is None:
                i -= 1
        segments[i]["steps"].append((t, lb))

    classes, quiet = collections.OrderedDict(), collections.OrderedDict()
    conf = collections.OrderedDict()
    for s in segments:
        exp = s["expected"]
        row = conf.setdefault(s["kind"] if exp is not None else "pause", collections.Counter())
        row.update(lb for _, lb in s["steps"])
        if exp:
            c = classes.setdefault(s["kind"], {"expected": exp, "trials": 0, "hits": 0, "correct": 0, "wrong": 0,
                                               "wrong_late": 0, "wrong_as": collections.Counter(), "latency": []})
            c["trials"] += 1
            good = [t for t, lb in s["steps"] if lb == exp]
            bad = [(t, lb) for t, lb in s["steps"] if lb != exp]
            c["correct"] += len(good)
            c["wrong"] += len(bad)
            c["wrong_late"] += sum(1 for t, _ in bad if t >= s["t0"] + window_s)
            c["wrong_as"].update(lb for _, lb in bad)
            if good:
                c["hits"] += 1
                c["latency"].append(good[0] - s["t0"])
            s["first_latency_s"] = (good[0] - s["t0"]) if good else None
        elif exp == "":
            q = quiet.setdefault(s["kind"], {"seconds": 0.0, "steps": 0, "as": collections.Counter()})
            q["seconds"] += s["t1"] - s["t0"]
            q["steps"] += len(s["steps"])
            q["as"].update(lb for _, lb in s["steps"])
    for c in classes.values():
        c["hit_rate"] = c["hits"] / c["trials"] if c["trials"] else 0.0
        n = c["correct"] + c["wrong"]
        c["wrong_ratio"] = c["wrong"] / n if n else 0.0
        lat = c.pop("latency")
        c["latency_mean_s"] = float(np.mean(lat)) if lat else None
        c["latency_max_s"] = float(np.max(lat)) if lat else None
        c["latencies_s"] = [round(x, 2) for x in lat]
        c["wrong_as"] = dict(c["wrong_as"])
    for q in quiet.values():
        q["per_min"] = q["steps"] / (q["seconds"] / 60.0) if q["seconds"] else 0.0
        q["as"] = dict(q["as"])

    trials = sum(c["trials"] for c in classes.values())
    hits = sum(c["hits"] for c in classes.values())
    correct = sum(c["correct"] for c in classes.values())
    wrong = sum(c["wrong"] for c in classes.values())
    lat_all = [s["first_latency_s"] for s in segments if s.get("first_latency_s") is not None]
    # idle false triggers: SSVEP = looking at the centre; hybrid = the worst no-command part
    # (talking or swallowing that steps the car forward is as bad as a false trigger at rest)
    if mode == "ssvep":
        idle_key = "idle"
    else:
        idle_key = max(quiet, key=lambda k: quiet[k]["per_min"]) if quiet else "relax"
    summary = {
        "trials": trials, "hits": hits, "hit_rate": hits / trials if trials else 0.0,
        "weakest": min(classes, key=lambda k: classes[k]["hit_rate"]) if classes else None,
        "min_hit_rate": min((c["hit_rate"] for c in classes.values()), default=0.0),
        "correct_steps": correct, "wrong_steps": wrong,
        "accuracy": correct / (correct + wrong) if correct + wrong else 0.0,
        "wrong_ratio": wrong / (correct + wrong) if correct + wrong else 0.0,
        "idle_key": idle_key, "idle_fp_per_min": quiet.get(idle_key, {}).get("per_min", 0.0),
        "latency_mean_s": float(np.mean(lat_all)) if lat_all else None,
    }
    fails = []
    if summary["min_hit_rate"] < CRITERIA["hit_rate"]:
        fails.append(f"hit rate of {summary['weakest']} {summary['min_hit_rate'] * 100:.0f}% < "
                     f"{CRITERIA['hit_rate'] * 100:.0f}%")
    if summary["wrong_ratio"] > CRITERIA["wrong_ratio"]:
        fails.append(f"wrong steps {summary['wrong_ratio'] * 100:.0f}% > {CRITERIA['wrong_ratio'] * 100:.0f}%")
    if summary["idle_fp_per_min"] > CRITERIA["idle_fp_per_min"]:
        fails.append(f"false triggers ({TITLE.get(idle_key, idle_key)}) {summary['idle_fp_per_min']:.1f}/min > "
                     f"{CRITERIA['idle_fp_per_min']:g}/min")
    if summary["latency_mean_s"] is None or summary["latency_mean_s"] > CRITERIA["latency_s"]:
        fails.append("mean latency " + ("n/a" if summary["latency_mean_s"] is None else
                                        f"{summary['latency_mean_s']:.1f} s") + f" > {CRITERIA['latency_s']:g} s")
    if mode == "ssvep" and quiet.get("eyes_closed", {}).get("steps", 0):
        fails.append("steps with eyes closed")
    summary["ready"] = not fails
    summary["fails"] = fails
    confusion = {"rows": list(conf), "cols": list(outputs),
                 "matrix": [[conf[r].get(c, 0) for c in outputs] for r in conf]}
    return classes, quiet, confusion, summary


def summary_line(summary):
    lat = summary["latency_mean_s"]
    s = (f"命中率 {summary['hit_rate'] * 100:.0f}%（最弱 {summary['weakest']} {summary['min_hit_rate'] * 100:.0f}%），"
         f"判斷正確率 {summary['accuracy'] * 100:.0f}%（{summary['correct_steps']} 對 / {summary['wrong_steps']} 錯），"
         f"{TITLE_ZH.get(summary['idle_key'], summary['idle_key'])}"
         f"誤觸 {summary['idle_fp_per_min']:.1f}/分，平均延遲 " + ("-" if lat is None else f"{lat:.1f} s"))
    return s + (" -> 可以上場" if summary["ready"] else " -> 未達標：" + "；".join(summary["fails"]))


def print_report(classes, quiet, confusion, summary):
    print("\n=== Online check ===")
    print(f"  {'prompt':>10} {'-> step':>8} {'hits':>7} {'hit%':>5} {'correct':>8} {'wrong':>6}  "
          f"{'latency mean/max':>17}  wrong as")
    for k, c in classes.items():
        lat = "-" if c["latency_mean_s"] is None else f"{c['latency_mean_s']:.1f} / {c['latency_max_s']:.1f} s"
        print(f"  {k:>10} {c['expected']:>8} {c['hits']:>3}/{c['trials']:<3} {c['hit_rate'] * 100:4.0f}% "
              f"{c['correct']:>8} {c['wrong']:>6}  {lat:>17}  {c['wrong_as'] or ''}")
    for k, q in quiet.items():
        print(f"  {TITLE.get(k, k):>12}: {q['steps']} steps in {q['seconds']:.0f} s = {q['per_min']:.1f}/min "
              f"{q['as'] or ''}")
    print("\n  Confusion (rows = prompt, cols = step):")
    print("  " + " " * 12 + "".join(f"{c:>9}" for c in confusion["cols"]))
    for r, row in zip(confusion["rows"], confusion["matrix"]):
        print(f"  {r:>12}" + "".join(f"{n:9d}" for n in row))
    print("\n  " + summary_line(summary))


# -------------------------------------------------------------------- mock
class MockOperator:
    """Simulated operator following the prompts (--mock-eeg only)."""

    def __init__(self, src, prof, rng):
        self.src, self.prof, self.rng = src, prof, rng
        self.kind, self.next_blink, self.next_emg = None, 0.0, 0.0
        self.last_blink = -1e9          # unprompted blinks stay >= BLINK_SPACING_S apart (no accidental combos)

    BLINK_SPACING_S = 2.5

    def _natural_blink(self, t, lead_s=0.05):
        if t + lead_s - self.last_blink >= self.BLINK_SPACING_S:
            self.src.mock_blinks(1, lead_s=lead_s)
            self.last_blink = t + lead_s

    def start(self, kind, t):
        src, rng = self.src, self.rng
        self.kind = kind
        src.mock_eyes_closed = kind == "eyes_closed"
        look = kind[5:] if kind.startswith("look_") else kind
        src.mock_freq = self.prof["freqs"].get(look)
        if kind == "clench":
            src.mock_clench(dur_s=rng.uniform(0.5, 0.9), uv=rng.uniform(18.0, 30.0), lead_s=rng.uniform(0.5, 1.5))
        elif kind in ("clench2", "clench3"):
            src.mock_clenches(int(kind[-1]), lead_s=rng.uniform(0.5, 1.5))
        elif kind == "alpha":
            lead = rng.uniform(0.5, 1.0)
            src.mock_eyes_shut(rng.uniform(2.5, 3.5), lead_s=lead)
            self.last_blink = t + lead + 3.5
        elif kind == "blink_long":
            lead = rng.uniform(0.5, 1.5)
            src.mock_long_blink(rng.uniform(1.0, 1.4), lead_s=lead)
            self.last_blink = t + lead + 1.5
        elif kind in ("blink2", "blink3"):
            lead = rng.uniform(0.5, 1.5)
            src.mock_blinks(int(kind[-1]), lead_s=lead)
            self.last_blink = t + lead + 1.0
        elif kind == "pause" and rng.random() < 0.3:
            self._natural_blink(t, rng.uniform(0.2, 1.2))
        self.next_blink = self.next_emg = t + rng.uniform(0.5, 2.0)

    def tick(self, t):
        src, rng = self.src, self.rng
        if self.kind in ("relax", "head", "talk") and t >= self.next_blink:     # natural single blinks
            self._natural_blink(t)
            self.next_blink = t + rng.uniform(3.0, 4.5)
        if self.kind in ("talk", "swallow") and t >= self.next_emg:             # small, short EMG bursts
            if self.kind == "talk":
                src.mock_clench(dur_s=rng.uniform(0.1, 0.25), uv=rng.uniform(3.0, 6.0))
                self.next_emg = t + rng.uniform(0.4, 1.5)
            else:
                src.mock_clench(dur_s=rng.uniform(0.15, 0.25), uv=rng.uniform(4.0, 7.0))
                self.next_emg = t + rng.uniform(3.0, 4.0)


# -------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Online accuracy check (prompts + automatic scoring)")
    p.add_argument("--mode", choices=("ssvep", "hybrid"), default="ssvep")
    p.add_argument("--profile", default="default")
    p.add_argument("--subject", default=None, help="Name in the output files (default: the profile name)")
    p.add_argument("--turns", choices=("blink", "ssvep"), default="blink", help="Hybrid only, as hybrid_car")
    p.add_argument("--reps", type=int, default=5, help="Prompts per command (default 5)")
    p.add_argument("--trial-s", type=float, default=None, help="Seconds per prompt (default SSVEP 8, hybrid 5)")
    p.add_argument("--pause-s", type=float, default=2.0)
    p.add_argument("--stream", default=None)
    p.add_argument("--mock-eeg", action="store_true", help="Synthetic EEG; the simulated operator follows the prompts")
    p.add_argument("--mock-car", action="store_true", help="Accepted for symmetry: this check never drives the car")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--autostart", action="store_true", help="Start without waiting for SPACE")
    p.add_argument("--seed", type=int, default=None, help="Prompt order seed")
    args = p.parse_args()

    prof = load_profile(args.profile)
    subject = args.subject or prof["name"]
    hybrid = args.mode == "hybrid"
    trial_s = args.trial_s or (5.0 if hybrid else 8.0)
    labels, freqs = ordered_freqs(prof)
    freq_of = dict(zip(labels, freqs))
    actions = active_actions(prof["hybrid"], args.turns) if hybrid else {}
    by = "ssvep" if args.turns == "ssvep" else turns_by(prof["hybrid"])
    second = "blink3" if actions.get("blink3") and not actions.get("blink_long") else "blink_long"
    plan = build_plan(args.mode, labels, args.reps, trial_s, args.pause_s, args.turns, args.seed, by, second)
    total = sum(d for _, d in plan)
    print(f"[INFO] online check, {args.mode}{' (turns by: ' + by + ')' if hybrid else ''}, profile "
          f"{prof['name']}: {len(plan)} phases, about {total / 60:.1f} min")

    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    car = CarController(mock=True)
    car.send_command = lambda c, force=False: True       # never drives: timing only
    drv = StepDriver(car, prof["step_s"], prof["settle_s"])
    steps = []
    orig_execute = drv.execute

    def execute(label):
        ok = orig_execute(label)
        if ok:
            steps.append((time.time(), label))
        return ok

    drv.execute = execute
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = f"check_{subject}_{args.mode}_{stamp}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ctrl_log = LOG_DIR / f"{base}_ctrl.csv"
    if hybrid:
        ctrl = HybridController(src, prof, drv, ctrl_log, turns=args.turns)
        n_need = ctrl.n_need
        window_s = prof["window_s"] if args.turns == "ssvep" else 0.0
    else:
        ctrl = Controller(src, prof, drv, ctrl_log)
        n_need = ctrl.clf.n_need
        window_s = prof["window_s"]
    ctrl.start()
    outputs = [lb for lb in labels if not hybrid or lb in actions.values() or
               (args.turns == "ssvep" and lb in ("left", "right"))]

    screen = st.open_window(args.windowed, "Online check")
    w, h = screen.get_size()
    rects, _ = st.car_layout(w, h)
    if hybrid:
        targets = {lb: rects[lb] for lb in ("left", "right")} if args.turns == "ssvep" else {}
    else:
        targets = rects
    big, mid, small = st.Text(max(22, h // 22), mono=False), st.Text(max(18, h // 32)), st.Text(max(14, h // 48))
    cx, cy = w // 2, int(h * 0.55)
    y_prompt, y_count, y_fb = int(h * 0.76), int(h * 0.84), int(h * 0.91)

    rng = random.Random(args.seed)
    mock = MockOperator(src, prof, rng) if args.mock_eeg else None
    segments = []
    started, aborted = args.autostart, False
    phase_i, phase_t0 = -1, 0.0
    t_start = time.perf_counter()
    try:
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    aborted = True
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                    started = True
            if aborted:
                break
            t = time.perf_counter() - t_start
            screen.fill(st.BLACK)
            ready = src.n_total >= n_need + src.fs
            if phase_i < 0 and not (started and ready):
                for lb, r in targets.items():
                    st.draw_target(screen, r, freq_of[lb], t)
                msg = "Press SPACE to start" if not started else "Waiting for EEG ..."
                big.draw(screen, msg, (w // 2, y_prompt), st.WHITE, "center")
                small.draw(screen, f"{len(plan)} phases, ~{total / 60:.1f} min. Follow the prompts; stay still.",
                           (w // 2, y_count), st.GREY, "midtop")
                st.focus_hint(screen)
                pygame.display.flip()
                continue

            # advance the plan
            if phase_i < 0 or t - phase_t0 >= plan[phase_i][1]:
                if phase_i >= 0:
                    segments[-1]["t1"] = time.time()
                phase_i += 1
                if phase_i >= len(plan):
                    break
                if phase_i == 0:
                    src.start_recording()
                    ctrl.armed = True
                phase_t0 = t
                kind, _ = plan[phase_i]
                src.add_marker(marker_of(kind, args.mode), now())
                segments.append({"i": len(segments), "kind": kind, "t0": time.time(), "t1": None,
                                 "expected": expected_label(kind, args.mode, actions)})
                if kind == "eyes_open" or (hybrid and segments[-1]["expected"]):
                    st.beep()
                elif phase_i > 0 and plan[phase_i - 1][0] == "alpha":     # eyes closed: the beep says "open"
                    st.beep(1320.0)
                if mock:
                    mock.start(kind, t)
            if mock:
                mock.tick(t)

            kind, dur = plan[phase_i]
            seg = segments[-1]
            remaining = dur - (t - phase_t0)
            look = kind[5:] if kind.startswith("look_") else kind
            for lb, r in targets.items():
                st.draw_target(screen, r, freq_of[lb], t)
                if lb == look:
                    pygame.draw.rect(screen, st.RED, r.inflate(24, 24), 6)
            if kind != "eyes_closed":
                col = st.RED if kind == "idle" else st.GREY
                pygame.draw.line(screen, col, (cx - 14, cy), (cx + 14, cy), 3)
                pygame.draw.line(screen, col, (cx, cy - 14), (cx, cy + 14), 3)
            pcol = st.GREY if kind == "pause" else (st.YELLOW if seg["expected"] else st.WHITE)
            text = PROMPT[kind]
            if kind == "pause" and phase_i + 1 < len(plan):
                text += f"   (next: {PROMPT[plan[phase_i + 1][0]].split(':')[0]})"
            ptxt = big if len(text) < 48 else mid
            ptxt.draw(screen, text, (w // 2, y_prompt), pcol, "center")
            mid.draw(screen, f"{max(0.0, remaining):4.1f} s", (w // 2, y_count), pcol, "center")
            # feedback: last step, green = what was asked, red = something else
            if steps and time.time() - steps[-1][0] < 1.5:
                lb = steps[-1][1]
                owner = seg                    # hybrid: a step in the pause belongs to the prompt before
                if hybrid and seg["expected"] is None and len(segments) > 1:
                    owner = segments[-2]
                ok = lb == owner["expected"]
                big.draw(screen, f"-> {lb.upper()}", (w // 2, y_fb), st.GREEN if ok else st.RED, "center")
            n_done = sum(1 for s in segments if s["kind"] != "pause")
            n_all = sum(1 for k, _ in plan if k != "pause")
            small.draw(screen, f"{n_done}/{n_all}   steps {len(steps)}   ESC = stop", (10, 10), st.GREY)
            if hybrid:
                info = f"EMG {ctrl.det.env:5.1f}/{prof['hybrid']['clench_uv']:.1f} uV   " + (
                    f"clenches in combo {len(ctrl.det.ccombo.hits)}" if ctrl.det.ccombo else
                    f"Fp1 {ctrl.det.combo.det.last_peak_uv:5.0f}/{prof['hybrid']['blink_uv']:.0f} uV")
            else:
                info = "score-baseline " + " ".join(f"{lb} {s:+.3f}" for lb, s in zip(ctrl.labels, ctrl.scores))
            small.draw(screen, info + ("   [MOCK EEG]" if mock else ""), (10, h - 26), st.GREY)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        ctrl.armed = False
        if segments and segments[-1]["t1"] is None:
            segments[-1]["t1"] = time.time()
        time.sleep(0.2)
        drv.stop()
        ctrl.close()
        pygame.quit()
        rec_path = None
        if segments:
            src.add_marker("end", now())
            meta = {"subject": subject, "kind": "online_check", "mode": args.mode, "turns": args.turns,
                    "freqs": freq_of, "stim_s": trial_s, "pause_s": args.pause_s, "reps": args.reps,
                    "aborted": aborted, "mock": args.mock_eeg, "profile": prof["name"]}
            try:
                rec_path = src.stop_recording(RECORDING_DIR / f"{base}.npz", meta)
            except RuntimeError as e:
                print(f"[WARN] {e}")
        src.close()

    if not segments:
        print("[INFO] Nothing done.")
        sys.exit(1)
    classes, quiet, confusion, summary = score(segments, steps, args.mode, window_s, outputs)
    print_report(classes, quiet, confusion, summary)
    t_ref = segments[0]["t0"]
    out = {"subject": subject, "profile": prof["name"], "mode": args.mode, "turns": args.turns if hybrid else None, "turns_by": by if hybrid else None,
           "mock": args.mock_eeg, "aborted": aborted, "reps": args.reps, "trial_s": trial_s,
           "criteria": CRITERIA, "summary": summary, "summary_line": summary_line(summary),
           "classes": classes, "quiet": quiet, "confusion": confusion,
           "steps": [{"t": round(t - t_ref, 3), "label": lb} for t, lb in steps],
           "recording": str(rec_path) if rec_path else None, "controller_log": str(ctrl_log)}
    json_path = LOG_DIR / f"{base}.json"
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = LOG_DIR / f"{base}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["index", "prompt", "expected", "start_s", "dur_s", "steps", "correct", "wrong", "wrong_as",
                     "first_correct_s"])
        for s in segments:
            exp = s["expected"]
            labs = [lb for _, lb in s["steps"]]
            fl = s.get("first_latency_s")
            wr.writerow([s["i"], s["kind"], "(pause)" if exp is None else (exp or "(none)"),
                         f"{s['t0'] - t_ref:.2f}", f"{s['t1'] - s['t0']:.2f}", " ".join(labs),
                         sum(1 for lb in labs if exp and lb == exp), sum(1 for lb in labs if exp is not None and lb != exp),
                         " ".join(lb for lb in labs if exp is not None and lb != exp),
                         "" if fl is None else f"{fl:.2f}"])
    print(f"\n[OK] {json_path}\n[OK] {csv_path}" + (f"\n[OK] {rec_path}" if rec_path else ""))
    sys.exit(0)


if __name__ == "__main__":
    main()
