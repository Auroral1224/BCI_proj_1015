"""
Headless acceptance test of the hybrid controls (mock EEG + mock car, no window).

Per round: 5 clenches, 5 double blinks, 5 long blinks (eyes shut 1 s), 30 s of natural
single blinks (and with --talk, 30 s of small talking/swallowing EMG bursts).

  python -m final.hybrid_autotest --profile mockhybrid --rounds 3
  python -m final.hybrid_autotest --profile mockbase3 --turns ssvep      # mode B

Pass criteria (exit code 0 only if all hold, every round):
  clench 5 -> forward 5, nothing else | blink2 5 -> left >= 4, wrong <= 1
  long blink 5 -> right >= 4, wrong <= 1 | natural blinks 30 s (and talk 30 s) -> 0 steps
  blink2 x3 back to back (0.3 s pause) -> exactly 3 left (the largest combo is sent at once);
  long blink x3 (0.5 s open between) -> exactly 3 right; long blinks 0.5 s -> nothing;
  blink x3 -> one left + "too many" (12/15: the long blink replaced blink x3)
Pause gesture (profiles with pause_hold_s > 0): hold a clench 2 s -> PAUSED, no step; a clench
while paused -> no step; hold again -> ARMED, no step; the next clench steps again.
Clench combos (profile turns_by "clench", the default since 12/11): clench x1 / x2 / x3, 5 each
-> forward / left (>= 4, wrong <= 1) / right (>= 4, wrong <= 1); 3 combos back to back -> exactly 3;
4 clenches -> one right + "too many" (combos must be > clench_combo_gap_s apart); single blinks 30 s and talk/swallow EMG 30 s -> 0 steps.
Mixed (turns_by "mixed", 12/15): clench x1 5 -> forward; clench x2 / blink x2 / eyes shut 2-3 s
(alpha) 5 each -> right / left / forward (>= 4, wrong <= 1); 3 back to back -> exactly 3; clench x3
-> one right + "too many"; eyes shut 0.5 s, single blinks 30 s, talk EMG 30 s -> 0 steps.
Mode B (--turns ssvep): clench 5 -> forward 5; gaze left / right 10 s -> >= 3 correct,
<= 1 wrong after the first window; centre 30 s -> <= 1 step.
Latency = from the end of the clench / last blink to the command (mean, max).
"""

import argparse
import collections
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import CarController  # noqa: E402
from final.car_driver import StepDriver  # noqa: E402
from final.config import LOG_DIR, load_profile  # noqa: E402
from final.eeg_source import EEGSource  # noqa: E402
from final.hybrid import HybridController, active_actions, max_combo, turns_by  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Headless hybrid acceptance test")
    p.add_argument("--profile", default="mockhybrid")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--turns", choices=("blink", "ssvep"), default="blink")
    p.add_argument("--turns-by", choices=("clench", "blink", "mixed"), default=None,
                   help="Override the profile's hybrid.turns_by (default: the profile's, normally clench)")
    p.add_argument("--talk", action="store_true",
                   help="Add 30 s of small EMG bursts (talking / swallowing); always on with turns_by clench")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    rnd_ = random.Random(args.seed)
    prof = load_profile(args.profile)
    hp = prof["hybrid"]
    if args.turns_by:
        hp["turns_by"] = args.turns_by
    by = "ssvep" if args.turns == "ssvep" else turns_by(hp)
    acts = active_actions(hp, args.turns)
    print(f"[INFO] turns by {by}: {acts}")
    src = EEGSource(mock=True).start()
    car = CarController(mock=True)
    car.send_command = lambda c, force=False: True
    drv = StepDriver(car, prof["step_s"], prof["settle_s"])
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"hybrid_autotest_{prof['name']}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    ctrl = HybridController(src, prof, drv, log, turns=args.turns)
    ctrl.armed = True
    ctrl.start()
    fs = src.fs
    while src.n_total < ctrl.n_need + fs:      # controller runs once its window is full (3 s in mode B)
        time.sleep(0.1)
    latencies = []

    def executed_between(s0, s1):
        with ctrl.lock:
            return [h for h in ctrl.history if h["executed"] and s0 <= h["end"] < s1]

    def wait_idle():
        while drv.busy:
            time.sleep(0.05)

    def event_block(name, label, fire, n=5, gap=(3.0, 3.6)):
        """Fire n events; each must give `label` (matched within 2.5 s after its end)."""
        seg0 = src.n_total
        hits = 0
        for _ in range(n):
            wait_idle()
            s, e = fire()
            time.sleep(max(0.0, (e - src.n_total) / fs) + rnd_.uniform(*gap))
            got = [h for h in executed_between(s, e + int(2.5 * fs)) if h["label"] == label]
            if got:
                hits += 1
                latencies.append((name, (got[0]["end"] - e) / fs))
        seg = executed_between(seg0, src.n_total)
        cnt = collections.Counter(h["label"] for h in seg)
        wrong = len(seg) - cnt[label]
        return hits, wrong, dict(cnt)

    def quiet_block(seconds, fire_one, gap):
        """Only no-action artifacts for `seconds`; returns (#artifacts, unwanted steps)."""
        s0, t_end, n = src.n_total, time.time() + seconds, 0
        while time.time() < t_end:
            fire_one()
            n += 1
            time.sleep(rnd_.uniform(*gap))
        time.sleep(1.5)                       # let a pending combo close
        seg = executed_between(s0, src.n_total)
        return n, len(seg), dict(collections.Counter(h["label"] for h in seg))

    def burst_block(k, groups, pause_s):
        """`groups` k-blink combos back to back: each group starts pause_s after the previous
        group's last blink is over (peak + 150 ms), i.e. ~pause_s + 0.4 s peak to peak."""
        wait_idle()
        time.sleep(1.0)
        s0 = src.n_total
        lead = 0.05
        for _ in range(groups):
            _, e = src.mock_blinks(k, lead_s=lead)
            lead = (e - src.n_total) / fs + pause_s
        time.sleep(max(0.0, (e - src.n_total) / fs) + 3.0)
        seg = executed_between(s0, src.n_total)
        cnt = collections.Counter(h["label"] for h in seg)
        label = acts.get(f"blink{k}", "")
        return cnt[label], len(seg) - cnt[label], dict(cnt)

    def long_burst(dur_s, groups, open_s):
        """`groups` long blinks of dur_s, eyes open open_s in between."""
        wait_idle()
        time.sleep(1.0)
        s0 = src.n_total
        lead = 0.05
        for _ in range(groups):
            _, e = src.mock_long_blink(dur_s, lead_s=lead)
            lead = (e - src.n_total) / fs + open_s
        time.sleep(max(0.0, (e - src.n_total) / fs) + 3.0)
        seg = executed_between(s0, src.n_total)
        cnt = collections.Counter(h["label"] for h in seg)
        label = hp["actions"].get("blink_long", "")
        return cnt[label], len(seg) - cnt[label], dict(cnt)

    def all_between(s0, s1):
        with ctrl.lock:
            return [h for h in ctrl.history if s0 <= h["end"] < s1]

    def pause_block(hold_s):
        """Hold -> paused; clench -> nothing; hold -> armed; clench -> forward. Returns (ok, text)."""
        wait_idle()
        time.sleep(1.0)
        res = []
        for what, dur in (("hold", hold_s + 0.5), ("clench", 0.7), ("hold", hold_s + 0.5), ("clench", 0.7)):
            s, e = src.mock_clench(dur_s=dur, uv=rnd_.uniform(18.0, 30.0))
            time.sleep(max(0.0, (e - src.n_total) / fs) + 2.5)
            seg = all_between(s, src.n_total)
            res.append((what, [(h["event"], h["label"], h["executed"]) for h in seg], ctrl.armed))
        fwd = hp["actions"].get("clench", "forward")
        want = [("hold", [("clench_hold", "pause", False)], False),
                ("clench", [("clench", fwd, False)], False),
                ("hold", [("clench_hold", "resume", False)], True),
                ("clench", [("clench", fwd, True)], True)]
        ok = res == want
        def show(got):          # event/label, * = executed (a step was sent)
            return ",".join(ev + "/" + (lb or "-") + ("*" if ex else "") for ev, lb, ex in got) or "nothing"
        return ok, "; ".join(f"{w} {show(got)} -> {'ARMED' if arm else 'PAUSED'}" for w, got, arm in res)

    def clench_burst(k, groups, pause_s):
        """`groups` k-clench combos back to back, pause_s from one group's last release to the next."""
        wait_idle()
        time.sleep(1.0)
        s0 = src.n_total
        lead = 0.05
        for _ in range(groups):
            _, e = src.mock_clenches(k, lead_s=lead)
            lead = (e - src.n_total) / fs + pause_s
        time.sleep(max(0.0, (e - src.n_total) / fs) + 3.0)
        with ctrl.lock:
            seg = [h for h in ctrl.history if s0 <= h["end"] < src.n_total]
        ex = [h for h in seg if h["executed"]]
        cnt = collections.Counter(h["label"] for h in ex)
        return cnt, collections.Counter(h["event"] for h in seg)

    def gaze_block(label, seconds):
        src.mock_freq = prof["freqs"].get(label)
        s0 = src.n_total
        time.sleep(seconds)
        s1 = src.n_total
        src.mock_freq = None
        seg = [h for h in executed_between(s0, s1) if h["event"] == "ssvep"]
        late = [h for h in seg if h["end"] >= s0 + int(prof["window_s"] * fs)]
        cnt = collections.Counter(h["label"] for h in seg)
        return cnt.get(label, 0), sum(1 for h in late if h["label"] != label), dict(cnt)

    clench = lambda: src.mock_clench(dur_s=rnd_.uniform(0.5, 0.9), uv=rnd_.uniform(18.0, 30.0))  # noqa: E731
    passed = True
    try:
        for r in range(1, args.rounds + 1):
            print(f"=== round {r} ===")
            label = hp["actions"].get("clench", "forward")
            fire1 = (lambda: src.mock_clenches(1)) if by in ("clench", "mixed") else clench
            hits, wrong, cnt = event_block("clench", label, fire1)
            ok = hits == 5 and wrong == 0
            print(f"  clench  x5 -> {label}: {hits} correct, {wrong} wrong {cnt}  {'PASS' if ok else 'FAIL'}")
            passed &= ok
            hold = float(hp.get("pause_hold_s") or 0.0)
            if hold:
                ok, text = pause_block(hold)
                print(f"  pause gesture (hold {hold + 0.5:g} s): {text}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
            if by == "mixed":
                fires = (("clench2", lambda: src.mock_clenches(2)), ("blink2", lambda: src.mock_blinks(2)),
                         ("alpha", lambda: src.mock_eyes_shut(rnd_.uniform(2.0, 3.0))))
                for name, fire in fires:
                    label = acts.get(name, "")
                    hits, wrong, cnt = event_block(name, label, fire, gap=(3.0, 3.8))
                    ok = hits >= 4 and wrong <= 1
                    print(f"  {name:>7} x5 -> {label}: {hits} correct, {wrong} wrong {cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                gap = float(hp.get("clench_combo_gap_s", 0.8))
                right = acts.get("clench2", "right")
                cnt, evs = clench_burst(2, 3, gap + 0.4)
                ok = cnt[right] == 3 and sum(cnt.values()) == 3
                print(f"  clench2 x3 back to back ({gap + 0.4:.2f} s pause) -> {right}: {dict(cnt)}  "
                      f"{'PASS' if ok else 'FAIL'}")
                passed &= ok
                cnt, evs = clench_burst(3, 1, 0.0)
                ok = cnt == collections.Counter({right: 1}) and evs["clench_extra"] >= 1
                print(f"  clench x3 -> one {right} + 'too many': {dict(cnt)} events {dict(evs)}  "
                      f"{'PASS' if ok else 'FAIL'}")
                passed &= ok
                good, wrong, cnt = burst_block(2, 3, 0.3)
                ok = good == 3 and wrong == 0
                print(f"  blink2  x3 back to back (0.30 s pause) -> {acts.get('blink2')}: {good} correct, "
                      f"{wrong} wrong {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
                n, bad, cnt = quiet_block(15.0, lambda: src.mock_long_blink(0.5), (2.5, 3.5))
                ok = bad == 0
                print(f"  eyes shut 0.5 s, no alpha ({n}): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
                n, bad, cnt = quiet_block(30.0, lambda: src.mock_blinks(1), (3.0, 4.5))
                ok = bad == 0
                print(f"  natural single blinks 30s ({n} blinks): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
            elif by == "clench":
                for k in (2, 3):
                    label = hp["actions"].get(f"clench{k}", "")
                    hits, wrong, cnt = event_block(f"clench{k}", label, lambda k=k: src.mock_clenches(k))
                    ok = hits >= 4 and wrong <= 1
                    print(f"  clench{k} x5 -> {label}: {hits} correct, {wrong} wrong {cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                gap = float(hp.get("clench_combo_gap_s", 0.8))
                for k, pause in ((3, gap + 0.4), (2, gap + 0.4), (1, gap + 0.4)):
                    # groups must be more than clench_combo_gap_s apart: a clench sooner after a full combo
                    # is "too many" (a single clench is mapped, so it cannot be told from a new group)
                    label = hp["actions"].get("clench" if k == 1 else f"clench{k}", "")
                    cnt, evs = clench_burst(k, 3, pause)
                    ok = cnt[label] == 3 and sum(cnt.values()) == 3
                    print(f"  clench{k if k > 1 else ''} x3 back to back ({pause:.2f} s pause) -> {label}: "
                          f"{dict(cnt)}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                cnt, evs = clench_burst(4, 1, 0.0)
                ok = cnt == collections.Counter({hp["actions"].get("clench3", "right"): 1}) and evs["clench_extra"] >= 1
                print(f"  clench x4 -> one {hp['actions'].get('clench3', 'right')} + 'too many': {dict(cnt)} "
                      f"events {dict(evs)}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
                n, bad, cnt = quiet_block(30.0, lambda: src.mock_blinks(1), (3.0, 4.5))
                ok = bad == 0
                print(f"  natural single blinks 30s ({n} blinks, ignored): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
            elif args.turns == "blink":
                long_lb = hp["actions"].get("blink_long", "")
                fires = [("blink2", lambda: src.mock_blinks(2))]
                if long_lb:
                    fires.append(("blink_long", lambda: src.mock_long_blink(rnd_.uniform(0.95, 1.4))))
                else:
                    fires.append(("blink3", lambda: src.mock_blinks(3)))
                for name, fire in fires:
                    label = hp["actions"].get(name, "")
                    hits, wrong, cnt = event_block(name, label, fire, gap=(3.0, 3.8))
                    ok = hits >= 4 and wrong <= 1
                    print(f"  {name:>10} x5 -> {label}: {hits} correct, {wrong} wrong {cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                if long_lb:
                    good, wrong, cnt = long_burst(1.0, 3, 0.5)
                    ok = good == 3 and wrong == 0
                    print(f"  blink_long x3 back to back (0.50 s open) -> {long_lb}: {good} correct, {wrong} wrong "
                          f"{cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                    n, bad, cnt = quiet_block(15.0, lambda: src.mock_long_blink(0.45), (2.5, 3.5))
                    ok = bad == 0
                    print(f"  short eye closures 0.45 s ({n}): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                    wait_idle()
                    time.sleep(1.0)
                    s0 = src.n_total
                    _, e = src.mock_blinks(3)
                    time.sleep(max(0.0, (e - src.n_total) / fs) + 3.0)
                    with ctrl.lock:
                        seg = [h for h in ctrl.history if s0 <= h["end"] < src.n_total]
                    ex = collections.Counter(h["label"] for h in seg if h["executed"])
                    evs = collections.Counter(h["event"] for h in seg)
                    left = hp["actions"].get("blink2", "left")
                    ok = ex == collections.Counter({left: 1}) and evs["blink_extra"] >= 1
                    print(f"  blink x3 -> one {left} + 'too many': {dict(ex)} events {dict(evs)}  "
                          f"{'PASS' if ok else 'FAIL'}")
                    passed &= ok
                for k in sorted({max_combo(hp), 2}, reverse=True):
                    label = hp["actions"].get(f"blink{k}", "")
                    # the largest combo is sent at its last blink, so any pause works; smaller combos can only
                    # be told apart by time: peaks must be > combo_gap_s apart (pause = gap - 0.4 s + 0.15 s margin)
                    pause = 0.3 if k == max_combo(hp) else max(0.3, hp["combo_gap_s"] - 0.25)
                    good, wrong, cnt = burst_block(k, 3, pause)
                    ok = good == 3 and wrong == 0
                    print(f"  blink{k}  x3 back to back ({pause:.2f} s pause) -> {label}: {good} correct, {wrong} wrong "
                          f"{cnt}  {'PASS' if ok else 'FAIL'}")
                    passed &= ok
                n, bad, cnt = quiet_block(30.0, lambda: src.mock_blinks(1), (3.0, 4.5))
                ok = bad == 0
                print(f"  natural single blinks 30s ({n} blinks): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
            else:
                for label in ("left", "right"):
                    good, late_wrong, cnt = gaze_block(label, 10.0)
                    ok = good >= 3 and late_wrong <= 1
                    print(f"  ssvep {label:>5} 10s: {good} correct, {late_wrong} wrong after transition {cnt}  "
                          f"{'PASS' if ok else 'FAIL'}")
                    passed &= ok
                s0 = src.n_total
                time.sleep(30.0)
                bad = executed_between(s0, src.n_total)
                ok = len(bad) <= 1
                print(f"  centre 30s: {len(bad)} unwanted  {'PASS' if ok else 'FAIL'}")
                passed &= ok
            if args.talk or by in ("clench", "mixed"):
                n, bad, cnt = quiet_block(30.0, lambda: src.mock_clench(dur_s=rnd_.uniform(0.1, 0.25),
                                                                       uv=rnd_.uniform(3.0, 6.0)), (0.4, 1.5))
                ok = bad == 0
                print(f"  talk/swallow EMG 30s ({n} bursts): {bad} unwanted {cnt}  {'PASS' if ok else 'FAIL'}")
                passed &= ok
    finally:
        ctrl.close()
        src.close()
    if latencies:
        print("\nLatency (event end -> command):")
        for name in dict.fromkeys(n for n, _ in latencies):
            v = [x for n, x in latencies if n == name]
            print(f"  {name:>7}: mean {sum(v) / len(v):+.2f} s, max {max(v):+.2f} s  (n={len(v)})")
    print(f"\nRESULT: {'PASS' if passed else 'FAIL'}   (log: {log})")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
