"""
Lab tool (NOT for the competition run): measure how far one step moves the car,
tune the step durations and the turning speed, then save them into a profile.

  python -m final.step_test --profile alice            # real car
  python -m final.step_test --mock-car

Keys (type in the console, then Enter):
  w / a / d          one FORWARD / LEFT / RIGHT step with the current duration
  w+ w- a+ a- d+ d-  change that step duration by 0.05 s
  a=0.09 / d=0.09    set that step duration (>= 0.05 s)
  8 / 7              turning speed down / up one level ('8' / '7' to the car; only between steps)
  s                  save step_s and car.turn_speed_down into the profile
  q                  quit
On connect the profile's speed setup is sent first ('7' x turn_speed_reset_up, '8' x
turn_speed_down); 8 / 7 here count on top of that, and "s" saves the total.
Turning less (12/15, target about 1/4 of the original turn): first note how far one turn
goes now (e.g. 4 turns in a row), then press 8 and compare; or shorten a / d (about 0.09 s).
Tip: FORWARD = about half a car length, so a wrong command is easy to undo.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.car_driver import StepDriver  # noqa: E402
from final.car_link import CarLink, speed_kwargs  # noqa: E402
from final.config import CAR_NAME, LOG_DIR, SPEED_DOWN_CMD, SPEED_UP_CMD, load_profile, save_profile, \
    turn_settings  # noqa: E402

KEY = {"w": "forward", "a": "left", "d": "right"}


def main():
    p = argparse.ArgumentParser(description="Tune step durations")
    p.add_argument("--profile", default="default")
    p.add_argument("--port", default=None)
    p.add_argument("--car-name", default=CAR_NAME)
    p.add_argument("--allow-no-echo", action="store_true",
                   help="Allow arming although the car never answered (a lost link then cannot be detected)")
    p.add_argument("--bt-reset", choices=("auto", "off"), default="auto",
                   help="auto (default): after 3 failed reconnect rounds turn Windows Bluetooth off and on")
    p.add_argument("--mock-car", action="store_true")
    args = p.parse_args()

    prof = load_profile(args.profile)
    print("[INFO] " + turn_settings(prof))
    print("[TIP] Before changing anything: note how far ONE turn goes now (e.g. a x4, measure the angle). "
          "Target: about 1/4 of it.")
    sk = speed_kwargs(prof)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    car_log = LOG_DIR / f"carlink_steptest_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    car = CarLink(port=args.port, mock=args.mock_car, car_name=args.car_name, **sk, log_path=car_log,
                  allow_no_echo=args.allow_no_echo, bt_reset=args.bt_reset)
    print(f"[INFO] Car link log: {car_log}")
    car.stop()
    drv = StepDriver(car, prof["step_s"], settle_s=0.0)
    down = sk["speed_down"]                    # total '8' minus '7' since the known start (reset_up)
    try:
        while True:
            print("  durations: " + ", ".join(f"{k}={v:.2f}s" for k, v in drv.step_s.items())
                  + f"   turn speed: '8' x {down} after '7' x {sk['reset_up']}"
                  + f"  (this session: '8' x {car.speed_sent[SPEED_DOWN_CMD]}, '7' x {car.speed_sent[SPEED_UP_CMD]})")
            cmd = input("[w/a/d, a+/a-/a=0.09, 8/7 speed, s=save, q=quit] > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                prof["step_s"] = dict(drv.step_s)
                prof.setdefault("car", {})["turn_speed_down"] = down
                print(f"  saved step_s and car.turn_speed_down {down} -> "
                      f"{save_profile(prof, prof['name'] if args.profile == 'default' else args.profile)}")
            elif cmd in KEY and not car.usable:
                print("  [WARN] car link not usable: " + car.status()[1] + "  |  " + car.detail_line()[1])
            elif cmd in KEY:
                drv.execute(KEY[cmd])
                time.sleep(drv.step_s[KEY[cmd]] + 0.1)
            elif cmd in (SPEED_DOWN_CMD, SPEED_UP_CMD):
                while drv.busy:                    # never while driving
                    time.sleep(0.02)
                if car.send_command(cmd, force=True) and car.send_command("0", force=True):
                    down = max(0, down + (1 if cmd == SPEED_DOWN_CMD else -1))
                else:
                    print("  [WARN] not sent (car link down)")
            elif len(cmd) == 2 and cmd[0] in KEY and cmd[1] in "+-":
                lb = KEY[cmd[0]]
                drv.step_s[lb] = max(0.05, round(drv.step_s[lb] + (0.05 if cmd[1] == "+" else -0.05), 2))
            elif len(cmd) > 2 and cmd[0] in KEY and cmd[1] == "=":
                try:
                    drv.step_s[KEY[cmd[0]]] = max(0.05, round(float(cmd[2:]), 3))
                except ValueError:
                    print("  e.g. a=0.09")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        car.stop()
        car.close()


if __name__ == "__main__":
    main()
