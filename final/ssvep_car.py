"""
SSVEP-controlled BCI car (EEG only).

Three flickering targets: LEFT, FORWARD (top) and RIGHT. Looking at one makes
the car take one step in that direction; keep looking to keep stepping. When no
target wins clearly, the car stays stopped.

Run from the repository root:
  python -m final.ssvep_car --mock-eeg --mock-car --windowed   # offline test
  python -m final.ssvep_car --profile alice                    # real hardware

Keys:
  SPACE  arm / disarm (the car moves only when ARMED)
  ESC    stop the car and quit
  Mock EEG only (simulated gaze):  A / W / D = look at left / forward / right,
                                   S = look at the centre, C = toggle eyes closed
  Mock car only:  R = reset the simulated car, K / L = simulate a lost car link
The car link (final/car_link.py) is watched: if it drops, the program disarms, shows a
red banner, reconnects on its own and stays DISARMED until SPACE.
"""

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python final/ssvep_car.py`

from final.car_driver import SimCar, StepDriver  # noqa: E402
from final.car_link import CarLink, speed_kwargs  # noqa: E402
from final.config import CAR_NAME, LOG_DIR, load_profile, ordered_freqs, turn_settings  # noqa: E402
from final.eeg_source import EEGSource  # noqa: E402
from final.ssvep import Decider, SSVEPClassifier, baseline_vector  # noqa: E402
from final import stimulus as st  # noqa: E402


class Controller(threading.Thread):
    """EEG -> scores -> decision -> step, every update_s seconds."""

    def __init__(self, src: EEGSource, prof: dict, driver: StepDriver, log_path: Path):
        super().__init__(daemon=True)
        self.src, self.prof, self.driver = src, prof, driver
        self.labels, self.freqs = ordered_freqs(prof)
        self.ch_idx = src.channel_index(prof["channels"])
        self.clf = SSVEPClassifier(src.fs, self.freqs, prof["harmonics"], prof["window_s"], prof["fbcca"])
        self.decider = Decider(self.labels, prof["score_threshold"], prof["margin"], prof["votes"],
                               baseline_vector(prof, self.labels))
        self.armed = False
        self.running = True
        self.scores = np.zeros(len(self.labels))       # adjusted: raw - idle baseline (what the rule uses)
        self.valid = np.ones(len(self.ch_idx), dtype=bool)
        self.last_decision = ""
        self.last_decision_t = 0.0
        self.mock_event = ""                           # set by the UI when a mock key is pressed (logged once)
        self.car_event = ""                            # car link lost / reconnected (logged once)
        self.can_arm = lambda: True                    # e.g. "the car link is up"
        self.log_f = open(log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        # score_* = raw classifier scores; adj_* = score - idle baseline (input of the decision rule)
        self.log.writerow(["time", "sample"] + [f"score_{lb}" for lb in self.labels] +
                          ["valid_ch", "candidate", "votes", "decision", "armed", "executed"] +
                          [f"adj_{lb}" for lb in self.labels] + ["mock_gaze", "mock_event", "car_event"])

    def set_armed(self, on: bool) -> bool:
        """Arm / disarm; disarming stops the car at once; arming is refused while can_arm() is False."""
        if on and not self.can_arm():
            self.last_decision, self.last_decision_t = "car offline", time.time()
            return False
        self.armed = on
        if not on:
            self.decider.reset()
            self.driver.stop()
        return True

    def link_lost(self, reason: str):
        """CarLink.on_lost callback: disarm and log the time."""
        self.set_armed(False)
        self.car_event = f"lost: {reason}"

    def link_back(self, port: str):
        self.car_event = f"reconnected {port}"

    def run(self):
        period = self.prof["update_s"]
        next_t = time.time()
        while self.running:
            next_t += period
            raw, end = self.src.latest(self.clf.n_need, self.ch_idx)
            if raw is not None:
                self.step(raw, end)
            time.sleep(max(0.0, next_t - time.time()))

    def step(self, raw, end):
        scores, valid = self.clf.scores(raw)
        self.valid = valid
        if scores is not None:
            self.scores = self.decider.adjust(scores)
        in_refractory = time.time() - self.driver.last_done < self.prof["refractory_s"]
        if self.driver.busy or in_refractory or not self.armed:
            self.decider.reset()
            decision = None
        else:
            decision = self.decider.update(scores)
        executed = False
        if decision:
            executed = self.driver.execute(decision)
            self.last_decision, self.last_decision_t = decision, time.time()
        self.log.writerow([f"{time.time():.3f}", end] +
                          [f"{s:.4f}" for s in (scores if scores is not None else [np.nan] * len(self.labels))] +
                          [int(valid.sum()), self.decider.candidate or "", self.decider.count,
                           decision or "", int(self.armed), int(executed)] +
                          [f"{s:.4f}" for s in (self.decider.adjust(scores) if scores is not None
                                                else [np.nan] * len(self.labels))] +
                          [self.mock_gaze(), self.mock_event, self.car_event])
        self.mock_event = self.car_event = ""

    def mock_gaze(self) -> str:
        """What the mock EEG simulates right now ('' with a real headset)."""
        if not getattr(self.src, "mock", False):
            return ""
        if getattr(self.src, "mock_eyes_closed", False):
            return "eyes_closed"
        f = getattr(self.src, "mock_freq", None)
        return next((lb for lb, v in zip(self.labels, self.freqs) if f is not None and v == f), "centre")

    def close(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)
        self.log_f.close()


def main():
    p = argparse.ArgumentParser(description="SSVEP BCI car")
    p.add_argument("--profile", default="default", help="Operator profile name (final/profiles/<name>.json)")
    p.add_argument("--port", default=None, help="Car serial port, e.g. COM7 (default: find --car-name, then scan)")
    p.add_argument("--car-name", default=CAR_NAME, help=f"Bluetooth name of the car (default {CAR_NAME})")
    p.add_argument("--allow-no-echo", action="store_true",
                   help="Allow arming although the car never answered (a lost link then cannot be detected)")
    p.add_argument("--bt-reset", choices=("auto", "off"), default="auto",
                   help="auto (default): after 3 failed reconnect rounds turn Windows Bluetooth off and on")
    p.add_argument("--stream", default=None, help="LSL stream name keyword, e.g. Cygnus")
    p.add_argument("--mock-eeg", action="store_true", help="Synthetic EEG (gaze simulated with A/W/D/S keys)")
    p.add_argument("--mock-car", action="store_true", help="No car: drive the on-screen simulated car")
    p.add_argument("--sim", action="store_true", help="Show the simulated car even with a real car")
    p.add_argument("--windowed", action="store_true", help="Run in a 1280x720 window instead of full screen")
    p.add_argument("--duration", type=float, default=0.0, help="Quit after this many seconds (0 = until ESC)")
    args = p.parse_args()

    prof = load_profile(args.profile)
    labels, freqs = ordered_freqs(prof)
    freq_of = dict(zip(labels, freqs))
    print("[INFO] Targets: " + ", ".join(f"{lb}={f:g}Hz" for lb, f in freq_of.items()))

    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    print("[INFO] " + turn_settings(prof))
    sim = SimCar() if (args.mock_car or args.sim) else None
    stamp = time.strftime('%Y%m%d_%H%M%S')
    car_log = LOG_DIR / f"carlink_{prof['name']}_{stamp}.csv"
    car = CarLink(port=args.port, mock=args.mock_car, car_name=args.car_name, **speed_kwargs(prof),
                  on_tx=sim.command if sim else None, log_path=car_log, allow_no_echo=args.allow_no_echo,
                  bt_reset=args.bt_reset)
    print(f"[INFO] Car link log: {car_log}")
    car.stop()
    driver = StepDriver(car, prof["step_s"], prof["settle_s"])

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"run_{prof['name']}_{stamp}.csv"
    ctrl = Controller(src, prof, driver, log_path)
    ctrl.can_arm = lambda: car.usable
    ctrl.car_event = car.setup_note                      # first log row: turning-speed commands sent
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    ctrl.start()

    screen = st.open_window(args.windowed, "SSVEP BCI Car")
    w, h = screen.get_size()
    rects, box = st.car_layout(w, h)
    big, small = st.Text(max(18, h // 30)), st.Text(max(14, h // 48))
    sim_area = pygame.Rect(0, 0, int(w * 0.34), int(h * 0.36))
    sim_area.midbottom = (w // 2, h - 10)
    label_gap = 8                                          # target label is drawn at rect.bottom + label_gap
    panel_y = rects["forward"].bottom + label_gap + big.font.get_linesize() + 8   # below the FORWARD label
    # fixation cross (where to look to keep the car still) at the targets' mid-height; the status
    # panel is split around it - score bars on its left, status text on its right - so no text
    # sits where the operator looks
    cx, cy = w // 2, int(h * 0.55)
    gap = 60                                               # clear space on each side of the cross
    px = rects["left"].right + 40                          # left column (score bars)
    bx = px + small.font.size("forward  ")[0]
    val_w = small.font.size("+0.000")[0]
    bar_w = max(40, min(int(w * 0.18), cx - gap - 8 - val_w - bx))
    rx = cx + gap                                          # right column (status)

    clock = pygame.time.Clock()
    t0 = time.perf_counter()
    frame_times = []
    mock_gaze = None
    running = True
    try:
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        ctrl.set_armed(not ctrl.armed)
                    elif args.mock_car and ev.key in (pygame.K_k, pygame.K_l):    # simulate a lost link
                        car.mock_fail("write" if ev.key == pygame.K_k else "silent")
                    elif args.mock_eeg and ev.key in (pygame.K_a, pygame.K_w, pygame.K_d, pygame.K_s):
                        mock_gaze = {pygame.K_a: "left", pygame.K_w: "forward",
                                     pygame.K_d: "right", pygame.K_s: None}[ev.key]
                        src.mock_freq = freq_of.get(mock_gaze) if mock_gaze else None
                        ctrl.mock_event = f"key_{pygame.key.name(ev.key)}"
                    elif args.mock_eeg and ev.key == pygame.K_c:
                        src.mock_eyes_closed = not src.mock_eyes_closed
                        ctrl.mock_event = "key_c"
                    elif sim and ev.key == pygame.K_r:
                        sim.reset()

            now = time.perf_counter()
            t = now - t0
            if args.duration and t >= args.duration:
                running = False
            dt = clock.tick() / 1000.0
            frame_times.append(now)
            if len(frame_times) > 120:
                frame_times.pop(0)
            if sim:
                sim.update(dt, driver.current)

            screen.fill(st.BLACK)
            for lb, r in rects.items():
                st.draw_target(screen, r, freq_of[lb], t)
                active = driver.current == lb
                big.draw(screen, f"{lb.upper()}  {freq_of[lb]:g}Hz", (r.centerx, r.bottom + label_gap),
                         st.GREEN if active else st.WHITE, "midtop")
                if active:
                    pygame.draw.rect(screen, st.GREEN, r.inflate(16, 16), 4)
            pygame.draw.line(screen, st.GREY, (cx - 12, cy), (cx + 12, cy), 2)
            pygame.draw.line(screen, st.GREY, (cx, cy - 12), (cx, cy + 12), 2)

            # status panel
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 10 else 0
            armed_txt = "ARMED" if ctrl.armed else "DISARMED (SPACE to arm)"
            big.draw(screen, armed_txt, (w // 2, panel_y), st.GREEN if ctrl.armed else st.YELLOW, "midtop")
            y = y0 = panel_y + big.font.get_linesize() + 6
            row = small.font.get_linesize() + 2
            thr = prof["score_threshold"]
            small.draw(screen, "score - baseline, red = threshold", (px, y), st.GREY)
            y += row
            for lb, s in zip(ctrl.labels, ctrl.scores):
                small.draw(screen, f"{lb:>7}", (px, y))
                pygame.draw.rect(screen, st.GREY, (bx, y + 3, bar_w, 12), 1)
                fill = min(1.0, max(0.0, s / max(thr * 2, 1e-6)))
                col = st.GREEN if lb == ctrl.decider.candidate else st.CYAN
                screen.fill(col, (bx, y + 3, int(bar_w * fill), 12))
                tx = bx + int(bar_w * 0.5)
                pygame.draw.line(screen, st.RED, (tx, y), (tx, y + 18), 2)
                small.draw(screen, f"{s:+.3f}", (bx + bar_w + 8, y))
                y += row
            n_ok = int(ctrl.valid.sum())
            sig_col = st.WHITE if n_ok == len(ctrl.valid) else (st.YELLOW if n_ok else st.RED)
            y = y0
            for txt, col in ((f"signal {n_ok}/{len(ctrl.valid)} ch", sig_col),
                             (f"votes {ctrl.decider.count}/{prof['votes']}", st.WHITE),
                             (f"steps {driver.n_steps}", st.WHITE), (f"{fps:4.0f} fps", st.GREY)):
                small.draw(screen, txt, (rx, y), col)
                y += row
            if time.time() - ctrl.last_decision_t < 1.0:
                big.draw(screen, f"-> {ctrl.last_decision.upper()}", (rx, y + 4), st.GREEN)
            if args.mock_eeg:
                gaze = "eyes closed" if src.mock_eyes_closed else (mock_gaze or "centre")
                small.draw(screen, f"[MOCK EEG] gaze: {gaze}   (A/W/D/S, C)", (10, h - 26), st.YELLOW)
            if sim:
                st.draw_sim(screen, sim_area, sim, driver.current, small)
            if args.mock_car:
                small.draw(screen, "[MOCK CAR] K / L = lose the link (write error / no echo)", (10, h - 50),
                           st.YELLOW)
            st.link_banner(screen, car)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        shutdown(screen if "screen" in locals() else None, driver, ctrl, src, car)
        print(f"[INFO] Log saved: {log_path}  (car link: {car_log})")


def shutdown(screen, driver, ctrl, src, car):
    """ESC, --duration or an exception: stop the car and confirm the STOP (up to 2 s)."""
    driver.stop()
    ctrl.close()
    src.close()
    if screen is not None and not car.mock:
        st.exit_screen(screen, ["STOP ..."])
    ok = car.close(confirm_s=2.0)
    if screen is not None and not ok and not car.mock:
        st.exit_screen(screen, ["STOP 未確認：請關車子電源", "STOP NOT CONFIRMED - TURN THE CAR OFF"], st.RED, 4.0)
    pygame.quit()


if __name__ == "__main__":
    main()
