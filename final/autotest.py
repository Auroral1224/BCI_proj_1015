"""
Headless acceptance test of the online loop (mock EEG + mock car, no window).
Works over SSH. Simulated gaze: forward, left, right (10 s each), centre (30 s),
eyes closed (10 s); repeated --rounds times. Counts executed steps per segment.

  python -m final.autotest --profile mocktest
  python -m final.autotest --profile mocktest --rounds 3 --ssvep-uv 2.0

Pass criteria (exit code 0 only if all hold, every round):
  - each direction: >= 3 correct steps, <= 1 wrong step after the first window_s
  - centre 30 s: <= 1 unwanted step;  eyes closed 10 s: 0 unwanted steps
"""

import argparse
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import CarController  # noqa: E402
from final.car_driver import StepDriver  # noqa: E402
from final.config import LOG_DIR, load_profile  # noqa: E402
from final.eeg_source import EEGSource  # noqa: E402
from final.ssvep_car import Controller  # noqa: E402

PLAN = [("forward", 10), ("left", 10), ("right", 10), ("idle", 30), ("eyes_closed", 10)]


def main():
    p = argparse.ArgumentParser(description="Headless mock acceptance test")
    p.add_argument("--profile", default="mocktest")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--ssvep-uv", type=float, default=None, help="Mock SSVEP amplitude (default 2.5 uV)")
    args = p.parse_args()

    prof = load_profile(args.profile)
    src = EEGSource(mock=True).start()
    if args.ssvep_uv is not None:
        src.mock_ssvep_uv = args.ssvep_uv
    car = CarController(mock=True)
    car.send_command = lambda c, force=False: True      # silence mock-car prints
    drv = StepDriver(car, prof["step_s"], prof["settle_s"])
    events = []
    orig = drv.execute

    def record(lb):
        ok = orig(lb)
        if ok:
            events.append((time.time(), lb))
        return ok

    drv.execute = record
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"autotest_{prof['name']}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    ctrl = Controller(src, prof, drv, log)
    ctrl.armed = True
    ctrl.start()
    time.sleep(prof["window_s"] + 1.5)

    passed = True
    try:
        for rnd in range(1, args.rounds + 1):
            print(f"=== round {rnd} ===")
            for gaze, dur in PLAN:
                src.mock_eyes_closed = gaze == "eyes_closed"
                src.mock_freq = prof["freqs"].get(gaze)
                t0 = time.time()
                time.sleep(dur)
                t1 = time.time()
                seg = [lb for t, lb in events if t0 <= t < t1]
                cnt = collections.Counter(seg)
                if gaze in prof["freqs"]:
                    late_wrong = sum(1 for t, lb in events if t0 + prof["window_s"] <= t < t1 and lb != gaze)
                    ok = cnt[gaze] >= 3 and late_wrong <= 1
                    print(f"  {gaze:>11} {dur:2d}s: {cnt[gaze]} correct, {len(seg) - cnt[gaze]} wrong "
                          f"({late_wrong} after transition) {'PASS' if ok else 'FAIL'}")
                else:
                    limit = 1 if gaze == "idle" else 0
                    ok = len(seg) <= limit
                    print(f"  {gaze:>11} {dur:2d}s: {len(seg)} unwanted {dict(cnt)} {'PASS' if ok else 'FAIL'}")
                passed &= ok
    finally:
        ctrl.close()
        src.close()
    print(f"\nRESULT: {'PASS' if passed else 'FAIL'}   (log: {log})")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
