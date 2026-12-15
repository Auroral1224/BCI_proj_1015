"""
Record a calibration session (all EEG channels + event markers) with the same
on-screen layout as the car program.

Each trial: CUE (target framed, no flicker) -> STIM (all targets flicker, look at
the framed one; "idle" trials = look at the centre cross) -> REST.
At the end: eyes closed / eyes open blocks (alpha baseline, backup paradigm).

  python -m final.record_session --subject alice                # real headset
  python -m final.record_session --subject test --mock-eeg --windowed --autostart

Output: final/recordings/<subject>_<YYYYmmdd_HHMMSS>.npz  -> python -m final.calibrate <file>
Keys: SPACE start, ESC abort (what was recorded so far is still saved).
"""

import argparse
import random
import sys
import time
from pathlib import Path

import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.config import RECORDING_DIR, load_profile, ordered_freqs  # noqa: E402
from final.eeg_source import EEGSource, now  # noqa: E402
from final import stimulus as st  # noqa: E402


def build_plan(labels, reps, cue_s, stim_s, rest_s, eyes_blocks, eyes_s, idle_per_block=2, seed=None):
    rng = random.Random(seed)
    plan = []
    for _ in range(reps):
        block = list(labels) + ["idle"] * idle_per_block
        rng.shuffle(block)
        for lb in block:
            plan += [("cue", lb, cue_s), ("stim", lb, stim_s), ("rest", lb, rest_s)]
    for _ in range(eyes_blocks):
        plan += [("eyes_closed", "", eyes_s), ("eyes_open", "", eyes_s)]
    return plan


def main():
    p = argparse.ArgumentParser(description="Record SSVEP calibration data")
    p.add_argument("--subject", required=True, help="Operator name (used for the file and profile)")
    p.add_argument("--profile", default=None, help="Profile whose frequencies to use (default: subject's, else default)")
    p.add_argument("--freqs", default=None, help="Override frequencies as left,forward,right, e.g. 8,12,15")
    p.add_argument("--reps", type=int, default=5, help="Trials per target (default 5)")
    p.add_argument("--cue", type=float, default=1.5)
    p.add_argument("--stim", type=float, default=5.0)
    p.add_argument("--rest", type=float, default=2.5)
    p.add_argument("--idle-per-block", type=int, default=2,
                   help="'Look at the centre' trials per block (idle baseline / false-trigger data, default 2)")
    p.add_argument("--eyes-blocks", type=int, default=3, help="Eyes closed/open pairs at the end")
    p.add_argument("--eyes", type=float, default=6.0)
    p.add_argument("--stream", default=None)
    p.add_argument("--mock-eeg", action="store_true")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--autostart", action="store_true", help="Start without waiting for SPACE")
    args = p.parse_args()

    prof = load_profile(args.profile or args.subject)
    if args.freqs:  # e.g. --freqs 8,12,15  (left,forward,right)
        vals = [float(x) for x in args.freqs.split(",")]
        prof["freqs"] = dict(zip(("left", "forward", "right"), vals))
    labels, freqs = ordered_freqs(prof)
    freq_of = dict(zip(labels, freqs))
    plan = build_plan(labels, args.reps, args.cue, args.stim, args.rest, args.eyes_blocks, args.eyes,
                      args.idle_per_block)
    total = sum(d for _, _, d in plan)
    print(f"[INFO] {len(plan)} phases, about {total / 60:.1f} min. Targets: {freq_of}")

    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    screen = st.open_window(args.windowed, "SSVEP calibration recording")
    w, h = screen.get_size()
    rects, _ = st.car_layout(w, h)
    big, small = st.Text(max(22, h // 22), mono=False), st.Text(max(14, h // 48))
    cx, cy = w // 2, int(h * 0.55)

    started = args.autostart
    phase_i, phase_start = -1, 0.0
    t0 = time.perf_counter()
    aborted = False
    if started:
        src.start_recording()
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
                for lb, r in rects.items():
                    st.draw_target(screen, r, freq_of[lb], t, flicker=False)
                big.draw(screen, "Press SPACE to start recording", (w // 2, cy), st.WHITE, "center")
                small.draw(screen, f"{len(plan)} phases, ~{total / 60:.1f} min. Stay still, jaw relaxed.",
                           (w // 2, cy + 50), st.GREY, "midtop")
                st.focus_hint(screen)
                pygame.display.flip()
                continue

            # advance the phase plan
            if phase_i < 0 or t - phase_start >= plan[phase_i][2]:
                phase_i += 1
                if phase_i >= len(plan):
                    break
                phase_start = t
                kind, lb, _ = plan[phase_i]
                src.add_marker(f"{kind}:{lb}" if lb else kind, now())
                if kind == "eyes_open":
                    st.beep()
                if args.mock_eeg:   # simulated subject follows the instructions
                    src.mock_freq = freq_of.get(lb) if kind == "stim" else None
                    src.mock_eyes_closed = kind == "eyes_closed"

            kind, lb, dur = plan[phase_i]
            remaining = dur - (t - phase_start)
            if kind in ("cue", "stim", "rest"):
                flicker = kind == "stim"
                for name, r in rects.items():
                    st.draw_target(screen, r, freq_of[name], t, flicker=flicker)
                    if kind != "rest" and name == lb:
                        pygame.draw.rect(screen, st.RED, r.inflate(20, 20), 5)
                cross_col = st.RED if (kind != "rest" and lb == "idle") else st.GREY
                pygame.draw.line(screen, cross_col, (cx - 14, cy), (cx + 14, cy), 3)
                pygame.draw.line(screen, cross_col, (cx, cy - 14), (cx, cy + 14), 3)
                msg = {"cue": f"Next: look at {'the centre +' if lb == 'idle' else lb.upper()}",
                       "stim": "", "rest": "Rest - blink now"}[kind]
                if msg:
                    big.draw(screen, msg, (w // 2, int(h * 0.80)), st.WHITE, "center")
            elif kind == "eyes_closed":
                big.draw(screen, "CLOSE your eyes and relax - open them at the beep", (w // 2, cy), st.WHITE, "center")
            else:
                big.draw(screen, "Eyes OPEN, look at the centre +", (w // 2, cy - 60), st.WHITE, "center")
                pygame.draw.line(screen, st.GREY, (cx - 14, cy), (cx + 14, cy), 3)
                pygame.draw.line(screen, st.GREY, (cx, cy - 14), (cx, cy + 14), 3)
            small.draw(screen, f"{phase_i + 1}/{len(plan)}  {kind} {lb}  {remaining:4.1f}s",
                       (10, h - 26), st.GREY)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        pygame.quit()
        path = None
        if started:
            src.add_marker("end", now())
            out = RECORDING_DIR / f"{args.subject}_{time.strftime('%Y%m%d_%H%M%S')}.npz"
            meta = {"subject": args.subject, "freqs": freq_of, "cue_s": args.cue, "stim_s": args.stim,
                    "rest_s": args.rest, "eyes_s": args.eyes, "idle_per_block": args.idle_per_block,
                    "aborted": aborted, "mock": args.mock_eeg,
                    "profile": prof["name"]}
            try:
                path = src.stop_recording(out, meta)
            except RuntimeError as e:
                print(f"[WARN] {e}")
        src.close()
        if path:
            print(f"[OK] Saved {path}")
            print(f"     Next: python -m final.calibrate {path}")


if __name__ == "__main__":
    main()
