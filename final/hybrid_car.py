"""
Hybrid car: jaw clench combos (default since 12/11: clench once = FORWARD one step,
twice = LEFT, three times = RIGHT; pause >= 1 s between commands; blinks ignored).
Profile hybrid.turns_by = "blink" gives the older mapping (clench = FORWARD, blink twice
= LEFT, long blink = eyes shut for long_blink_s (0.8 s) = RIGHT; 12/15 the long blink replaced
blink three times). turns_by = "mixed" (12/15): clench once OR alpha (eyes closed ~1-2 s)
= FORWARD, clench twice = RIGHT, blink twice = LEFT. Mapping and thresholds live in the profile's
"hybrid" section (hybrid_calibrate).

Mode B (--turns ssvep): LEFT / RIGHT by SSVEP (two flickering targets), FORWARD
by clench, so the control still contains EEG.

  python -m final.hybrid_car --profile alice
  python -m final.hybrid_car --profile alice --turns ssvep
  python -m final.hybrid_car --profile mockhybrid --mock-eeg --mock-car --windowed

Keys: SPACE arm / disarm, ESC quit, R reset the simulated car.
Pause gesture (legal in the race): hold a clench for pause_hold_s (1.5 s) = disarm / arm;
  it never steps, and an ordinary clench therefore fires on release.
Mock EEG: J = clench (press 2 / 3 times quickly for a combo), H = held clench (pause),
          B / N = blink x1 / x2, M = long blink (eyes shut 1 s), E = eyes shut 2.5 s with alpha; mode B also A / D = look left / right, S = centre.
Mock car: K / L = simulate a lost car link (write error / no echo for 4 s: a stall that clears
          without reopening the port).
The car link (final/car_link.py) is watched: if it drops, the program disarms, drops queued
commands, shows a red banner, reconnects on its own and stays DISARMED until re-armed.
"""

import argparse
import sys
import time
from pathlib import Path

import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.car_driver import SimCar, StepDriver  # noqa: E402
from final.car_link import CarLink, speed_kwargs  # noqa: E402
from final.config import CAR_NAME, LOG_DIR, load_profile, turn_settings  # noqa: E402
from final.eeg_source import EEGSource  # noqa: E402
from final.hybrid import HybridController, active_actions, clench_combos, uses_blinks  # noqa: E402
from final.ssvep_car import shutdown  # noqa: E402
from final import stimulus as st  # noqa: E402

EVENT_NAMES = {"clench": "CLENCH x1", "clench2": "CLENCH x2", "clench3": "CLENCH x3",
               "blink1": "BLINK x1", "blink2": "BLINK x2", "blink3": "BLINK x3", "blink4": "BLINK x4",
               "blink_long": "LONG BLINK", "alpha": "ALPHA (eyes closed)"}


def bar(screen, text, x, y, w, label, value, thr, vmax, col=st.CYAN, unit="uV", fmt="{:6.1f}"):
    text.draw(screen, label, (x, y))
    bx = x + text.font.size("EMG (clench) ")[0]
    pygame.draw.rect(screen, st.GREY, (bx, y + 3, w, 12), 1)
    screen.fill(col if value < thr else st.GREEN, (bx, y + 3, int(w * min(1.0, max(0.0, value / vmax))), 12))
    tx = bx + int(w * min(1.0, thr / vmax))
    pygame.draw.line(screen, st.RED, (tx, y), (tx, y + 18), 2)
    text.draw(screen, f"{fmt.format(value)} {unit}  (thr {fmt.format(thr).strip()})", (bx + w + 8, y))


def main():
    p = argparse.ArgumentParser(description="Hybrid (clench + blink) BCI car")
    p.add_argument("--profile", default="default")
    p.add_argument("--turns", choices=("blink", "ssvep"), default="blink",
                   help="blink = blink combos turn (default); ssvep = SSVEP turns, clench forward (mode B)")
    p.add_argument("--port", default=None, help="Car serial port, e.g. COM7 (default: find --car-name, then scan)")
    p.add_argument("--car-name", default=CAR_NAME, help=f"Bluetooth name of the car (default {CAR_NAME})")
    p.add_argument("--allow-no-echo", action="store_true",
                   help="Allow arming although the car never answered (a lost link then cannot be detected)")
    p.add_argument("--bt-reset", choices=("auto", "off"), default="auto",
                   help="auto (default): after 3 failed reconnect rounds turn Windows Bluetooth off and on")
    p.add_argument("--link-timeout", type=float, default=0.8,
                   help="Seconds without an echo to a STOP before the car counts as not answering (default 0.8)")
    p.add_argument("--turns-by", choices=("clench", "blink", "mixed"), default=None,
                   help="Override the profile's hybrid.turns_by (clench combos, blink combos, or mixed: "
                        "clench / alpha forward, clench x2 right, blink x2 left)")
    p.add_argument("--stream", default=None)
    p.add_argument("--mock-eeg", action="store_true")
    p.add_argument("--mock-car", action="store_true")
    p.add_argument("--sim", action="store_true", help="Show the simulated car even with a real car")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--duration", type=float, default=0.0, help="Quit after this many seconds (0 = until ESC)")
    args = p.parse_args()

    prof = load_profile(args.profile)
    hp = prof["hybrid"]
    if args.turns_by:
        hp["turns_by"] = args.turns_by
    acts = active_actions(hp, args.turns)
    combos = args.turns != "ssvep" and clench_combos(hp)
    blinks_on = args.turns != "ssvep" and uses_blinks(hp)
    throttle_s = float(hp.get("throttle_hold_s") or 0.0)
    throttle_lb = str(hp.get("throttle_action") or "forward")
    th_pulse = float(hp.get("throttle_pulse_s") or 0.0)
    th_pause = float(hp.get("throttle_pause_s") or 0.0)
    th_desc = f"pulse {th_pulse:g}s/{th_pause:g}s" if th_pulse > 0 else "continuous"
    print("[INFO] Mapping: " + (f"CLENCH HOLD >= {throttle_s:g}s = {throttle_lb.upper()} ({th_desc}), " if throttle_s else "")
          + ", ".join(f"{EVENT_NAMES.get(k, k)} = {v.upper()}" for k, v in acts.items())
          + ("; LEFT / RIGHT by SSVEP" if args.turns == "ssvep" else "")
          + (f"; pause >= {hp['clench_combo_gap_s']:g} s between commands" if combos else ""))
    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    print("[INFO] " + turn_settings(prof))
    sim = SimCar() if (args.mock_car or args.sim) else None
    stamp = time.strftime('%Y%m%d_%H%M%S')
    car_log = LOG_DIR / f"carlink_{prof['name']}_{stamp}.csv"
    car = CarLink(port=args.port, mock=args.mock_car, car_name=args.car_name, **speed_kwargs(prof),
                  on_tx=sim.command if sim else None, log_path=car_log, allow_no_echo=args.allow_no_echo,
                  bt_reset=args.bt_reset, timeout_s=args.link_timeout)
    print(f"[INFO] Car link log: {car_log}")
    car.stop()
    driver = StepDriver(car, prof["step_s"], prof["settle_s"])
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"hybrid_{prof['name']}_{stamp}.csv"
    ctrl = HybridController(src, prof, driver, log_path, turns=args.turns)
    ctrl.can_arm = lambda: car.usable
    ctrl.car_event = car.setup_note                      # first log row: turning-speed commands sent
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    ctrl.start()
    hold_s = 0.0 if throttle_s else float(hp.get("pause_hold_s") or 0.0)

    screen = st.open_window(args.windowed, "Hybrid BCI Car")
    w, h = screen.get_size()
    big, small = st.Text(max(18, h // 30)), st.Text(max(14, h // 48))
    warn = st.Text(max(18, h // 30), mono=False, zh=True)
    rects, _ = st.car_layout(w, h)
    targets = {lb: rects[lb] for lb in ("left", "right")} if args.turns == "ssvep" else {}
    sim_area = pygame.Rect(0, 0, int(w * 0.34), int(h * 0.36))
    sim_area.midbottom = (w // 2, h - 10)
    px = int(w * 0.30)
    bar_w = int(w * 0.16)
    cx, cy = w // 2, int(h * 0.55)

    clock = pygame.time.Clock()
    mock_end = 0                                   # sample where the last mock clench ends
    t0 = time.perf_counter()
    frame_times = []
    running = True
    try:
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k == pygame.K_ESCAPE:
                        running = False
                    elif k == pygame.K_SPACE:
                        ctrl.set_armed(not ctrl.armed)
                    elif sim and k == pygame.K_r:
                        sim.reset()
                    elif args.mock_car and k in (pygame.K_k, pygame.K_l):          # simulate a lost link
                        car.mock_fail("write" if k == pygame.K_k else "silent")
                    elif args.mock_eeg and k == pygame.K_j:          # quick presses queue up (combo)
                        lead = max(0.05, (mock_end - src.n_total) / src.fs + 0.35)
                        _, mock_end = src.mock_clench(dur_s=0.45, lead_s=lead)
                        ctrl.mock_event = "clench"
                    elif args.mock_eeg and k == pygame.K_h:                       # held clench = pause gesture
                        src.mock_clench(dur_s=hold_s + 0.5 if hold_s else 2.0)
                        ctrl.mock_event = "clench_hold"
                    elif args.mock_eeg and k in (pygame.K_b, pygame.K_n):
                        n = {pygame.K_b: 1, pygame.K_n: 2}[k]
                        src.mock_blinks(n)
                        ctrl.mock_event = f"blink{n}"
                    elif args.mock_eeg and k == pygame.K_e:                       # eyes shut 2.5 s, alpha
                        src.mock_eyes_shut(2.5)
                        ctrl.mock_event = "alpha"
                    elif args.mock_eeg and k == pygame.K_m:                       # eyes shut 1 s
                        src.mock_long_blink(1.0)
                        ctrl.mock_event = "blink_long"
                    elif args.mock_eeg and targets and k in (pygame.K_a, pygame.K_d, pygame.K_s):
                        src.mock_freq = {pygame.K_a: prof["freqs"]["left"], pygame.K_d: prof["freqs"]["right"],
                                         pygame.K_s: None}[k]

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
            for lb, r in targets.items():
                st.draw_target(screen, r, prof["freqs"][lb], t)
                big.draw(screen, f"{lb.upper()}  {prof['freqs'][lb]:g}Hz", (r.centerx, r.bottom + 8),
                         st.GREEN if driver.current == lb else st.WHITE, "midtop")
            if targets:
                pygame.draw.line(screen, st.GREY, (cx - 12, cy), (cx + 12, cy), 2)
                pygame.draw.line(screen, st.GREY, (cx, cy - 12), (cx, cy + 12), 2)

            y = int(h * 0.06)
            arm_hint = f"SPACE / clench {hold_s:g} s" if hold_s else "SPACE"
            big.draw(screen, "ARMED" if ctrl.armed else f"DISARMED ({arm_hint} to arm)", (w // 2, y),
                     st.GREEN if ctrl.armed else st.YELLOW, "midtop")
            y += big.font.get_linesize() + 10
            held = ctrl.det.clench.hold_s(src.fs)
            if throttle_s and (driver.throttling or held >= 0.15):
                if driver.throttling:
                    small.draw(screen, f"THROTTLE ON ({held:3.1f} s) -> {throttle_lb.upper()} (release to STOP)",
                               (w // 2, y), st.GREEN, "midtop")
                else:
                    small.draw(screen, f"clench held {held:3.2f} / {throttle_s:g} s -> THROTTLE",
                               (w // 2, y), st.CYAN, "midtop")
            elif hold_s and held >= 0.5:                                  # pause gesture in progress
                small.draw(screen, f"clench held {held:3.1f} / {hold_s:g} s -> "
                                   + ("PAUSE" if ctrl.armed else "RESUME"), (w // 2, y), st.CYAN, "midtop")
            y += small.font.get_linesize() + 4
            if throttle_s:
                small.draw(screen, f"{'HOLD>=' + f'{throttle_s:g}s':>9} = {throttle_lb.upper()} ({th_desc})",
                           (px, y), st.GREEN if driver.throttling else st.WHITE)
                y += small.font.get_linesize() + 2
            for key, label in acts.items():
                active = driver.current == label
                small.draw(screen, f"{EVENT_NAMES.get(key, key):>9} = {label.upper()}", (px, y),
                           st.GREEN if active else st.WHITE)
                y += small.font.get_linesize() + 2
            if targets:
                small.draw(screen, "   SSVEP = LEFT / RIGHT (look at the target)", (px, y), st.WHITE)
                y += small.font.get_linesize() + 2
            if combos:
                warn.draw(screen, f"每組之間停 1 秒  (PAUSE {max(1.0, hp['clench_combo_gap_s']):g} s BETWEEN COMMANDS)",
                          (px, y), st.GREY)
                y += warn.font.get_linesize() + 2
            y += 10
            vmax = max(3.0 * hp["clench_uv"], 1.0)
            bar(screen, small, px, y, bar_w, "EMG (clench)", ctrl.det.env, hp["clench_uv"], vmax)
            y += small.font.get_linesize() + 4
            if combos:
                n_c = len(ctrl.det.ccombo.hits)
                small.draw(screen, "clenches in combo: " + ("o " * n_c if n_c else "-"), (px, y),
                           st.CYAN if n_c else st.GREY)
                y += small.font.get_linesize() + 4
            if blinks_on:
                bar(screen, small, px, y, bar_w, "Fp1 (blink)", max(0.0, ctrl.det.combo.det.last_peak_uv),  # window max
                    hp["blink_uv"], 2.5 * hp["blink_uv"])
                y += small.font.get_linesize() + 4
                n_blinks = len(ctrl.det.combo.blinks)
                small.draw(screen, "blinks in combo: " + ("o " * n_blinks if n_blinks else "-"), (px, y),
                           st.CYAN if n_blinks else st.GREY)
                y += small.font.get_linesize() + 4
                lb = ctrl.det.long
                bar(screen, small, px, y, bar_w, "eyes shut", max(0.0, lb.level), lb.thr, 2.5 * lb.thr)
                y += small.font.get_linesize() + 4
                if lb.run is not None:
                    shut_s = (lb.run[1] - lb.run[0] + 1) / src.fs
                    small.draw(screen, f"eyes shut {shut_s:.1f} / {lb.n_min / src.fs:.1f} s", (px, y),
                               st.GREEN if lb.fired else st.CYAN)
                    y += small.font.get_linesize() + 4
            if "alpha" in acts:
                ad = ctrl.det.alpha
                bar(screen, small, px, y, bar_w, "alpha O1/O2", ad.ratio, ad.thr, 1.0, unit="", fmt="{:5.2f}")
                y += small.font.get_linesize() + 4
            if targets:
                small.draw(screen, "SSVEP (score - baseline): " + "  ".join(
                    f"{lb} {v:+.3f}" for lb, v in zip(ctrl.ssvep_labels, ctrl.ssvep_scores))
                    + f"  thr {prof['score_threshold']:.3f}  votes {ctrl.decider.count}/{prof['votes']}",
                    (px, y), st.CYAN)
                y += small.font.get_linesize() + 4
            n_ok, n_all = int(ctrl.det.valid.sum()), len(ctrl.det.valid)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 10 else 0
            blink_ok = not blinks_on or ctrl.det.combo.det.signal_ok      # Fp1 matters only for blinks
            fp1 = f"Fp1 {ctrl.det.combo.det.signal_msg}  " if blinks_on else ""
            refused = f" (refused {driver.n_refused}: car not answering)" if driver.n_refused else ""
            small.draw(screen, f"channels {n_ok}/{n_all}  {fp1}steps {driver.n_steps}{refused}  {fps:4.0f} fps", (px, y),
                       st.WHITE if blink_ok and n_ok >= 2 else st.YELLOW)
            y += small.font.get_linesize() + 8
            if time.time() - ctrl.last_event_t < 1.5:
                big.draw(screen, ctrl.last_event.upper(), (px, y), st.GREEN)
                y += big.font.get_linesize() + 4
            if time.time() - ctrl.extra_t < 2.5:
                warn.draw(screen, "咬太多下，請停 1 秒再重來  (TOO MANY CLENCHES)" if ctrl.extra_kind == "clench_extra" else
                          "眨太多下，請停 1 秒再重來  (TOO MANY BLINKS)", (px, y), st.RED)
            if args.mock_eeg:
                keys = ("J clench (x2 / x3 quickly = combo)" if combos else "J clench") + \
                    ", H hold clench, B/N blink x1/x2, M long blink, E eyes shut (alpha)" + (", A/D/S gaze" if targets else "")
                small.draw(screen, f"[MOCK EEG] {keys}", (10, 10), st.YELLOW)
            if args.mock_car:
                small.draw(screen, "[MOCK CAR] K / L = lose the link (write error / no echo)", (10, h - 26),
                           st.YELLOW)
            if sim:
                st.draw_sim(screen, sim_area, sim, driver.current, small)
            st.link_banner(screen, car)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        shutdown(screen, driver, ctrl, src, car)
        print(f"[INFO] Log saved: {log_path}  (car link: {car_log})")


if __name__ == "__main__":
    main()
