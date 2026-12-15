"""
Shared settings and per-operator profiles for the final BCI car competition.

A profile is a JSON file in final/profiles/<name>.json holding everything that is
tuned per operator (thresholds, window length, step sizes). Missing keys fall back
to DEFAULT_PROFILE, so a profile only needs the values that differ.
"""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILE_DIR = ROOT / "profiles"
RECORDING_DIR = ROOT / "recordings"
LOG_DIR = ROOT / "logs"

# Channel order of the lab's Cygnus headset (see starter_car.py notes)
CYGNUS_CHANNELS = ("Fp1", "Fp2", "T7", "T8", "O1", "O2", "Fz", "Pz")

# Control classes and the Arduino car command each one sends
LABELS = ("left", "forward", "right")
CAR_CMD = {"forward": "1", "left": "3", "right": "4"}

# Bluetooth name of the lab car in use (12/8: CECNL1, MAC 00:22:04:00:08:9E, COM7 on the laptop);
# --car-name overrides. Used to find the car's COM port when --port is not given.
CAR_NAME = "CECNL1"

# Car firmware commands that change the turning speed (12/15; effect per command, limits and
# whether it survives a power cycle / Bluetooth reconnect are unknown - measure in the lab)
SPEED_UP_CMD, SPEED_DOWN_CMD = "7", "8"

DEFAULT_PROFILE = {
    "name": "default",
    # Flicker frequency (Hz) of each on-screen target. Avoid pairs where one is a
    # harmonic of another (e.g. 7.5 & 15), and avoid 10 Hz (alpha band).
    "freqs": {"left": 9.0, "forward": 12.0, "right": 15.0},
    "channels": ["O1", "O2", "Pz"],
    "harmonics": 3,
    "fbcca": True,          # filter-bank CCA (better on short windows)
    "window_s": 2.0,        # EEG analysis window
    "update_s": 0.2,        # classifier update interval
    # Per-label mean score while looking at the centre (set by calibrate.py). The
    # decision rule works on adjusted score = score - baseline[label]; labels
    # missing here (and profiles without this key) use 0.
    "baseline": {},
    # Decision rule on the adjusted score (raw score 0..1 = squared canonical correlation):
    "score_threshold": 0.15,  # best adjusted score must reach this ...
    "margin": 0.03,           # ... and beat the runner-up by this much ...
    "votes": 3,               # ... for this many consecutive updates
    "refractory_s": 0.5,      # ignore decisions for this long after each step
    # Step control: each decision drives the car for a fixed time, then STOP
    "step_s": {"forward": 0.6, "left": 0.35, "right": 0.35},
    "settle_s": 0.3,          # pause after a step before the next one may start
    # Turning speed (final/car_link.py, sent after every (re)connect, before the car can be armed,
    # never while driving): first SPEED_UP '7' x turn_speed_reset_up (push the speed to its top =
    # a known start, if the firmware has a top), then SPEED_DOWN '8' x turn_speed_down. 0 = not sent.
    # The other way to turn less: shorter step_s.left / right (down to 0.05 s).
    "car": {"turn_speed_down": 0, "turn_speed_reset_up": 0},
    # Hybrid control (final/hybrid_car.py): jaw clench combos (EMG), optionally blink combos (EOG on Fp1).
    # Thresholds are set per operator by final/hybrid_calibrate.py.
    "hybrid": {
        # turns_by "clench" (default, 12/11): clench x1 / x2 / x3 = forward / left / right, blinks ignored;
        # "blink": clench = forward, blink x2 / x3 = left / right (the clench2 / clench3 entries are ignored)
        "turns_by": "clench",
        "actions": {"clench": "forward", "clench2": "left", "clench3": "right",
                    "blink2": "left", "blink3": "right"},  # others: no action
        "clench_combo_gap_s": 0.8,     # relax gap (release -> next clench) below this = same combo;
                                       # a single clench is sent this long after its release
        "clench_band": [30.0, 200.0],  # Hz, EMG band (60 Hz and harmonics are notched out)
        "clench_uv": 6.0,              # 2nd-largest in-band RMS over the usable channels must exceed this ...
        "clench_min_s": 0.3,           # ... for this long = one clench (one step)
        "clench_release_s": 0.2,       # below threshold this long before the next clench counts
        "pause_hold_s": 1.5,           # clench held this long = pause / resume (no step); then a normal
                                       # clench fires on release. 0 = no pause gesture (fires at clench_min_s)
        "blink_channel": "Fp1",
        "blink_uv": 80.0,              # blink peak height on the low-passed blink channel
        "combo_gap_s": 0.7,            # blinks closer than this belong to the same combo
        "combo_lock_s": 0.25,          # a 3-blink combo is sent at once; blinks this soon after it are dropped
        "queue_s": 1.5,                # a command blocked by the previous step waits this long, then is dropped
        "blink_guard_s": 0.3,          # blinks this close to EMG activity are ignored (a clench smears into Fp1),
        "blink_guard_level": 1.0,      # ... where EMG activity = level >= this fraction of clench_uv
                                       # (lower values fall into the resting EMG range and veto real blinks)
        "update_s": 0.05,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def profile_path(name: str) -> Path:
    p = Path(name)
    if p.suffix == ".json" or p.exists():
        return p
    return PROFILE_DIR / f"{name}.json"


def load_profile(name: str = "default") -> dict:
    path = profile_path(name)
    if not path.exists():
        if name != "default":
            print(f"[WARN] Profile '{path}' not found, using built-in defaults.")
        return copy.deepcopy(DEFAULT_PROFILE)
    with open(path, encoding="utf-8") as f:
        prof = _merge(DEFAULT_PROFILE, json.load(f))
    print(f"[INFO] Loaded profile: {path}")
    return prof


def save_profile(profile: dict, name: str) -> Path:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    path = profile_path(name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)
    return path


def turn_settings(profile: dict) -> str:
    """One line for the console: how far one turn goes."""
    st, car = profile["step_s"], profile.get("car", {})
    return (f"turn: step_s left {st.get('left', 0):g} s / right {st.get('right', 0):g} s, "
            f"speed '7' x {int(car.get('turn_speed_reset_up', 0))} then '8' x {int(car.get('turn_speed_down', 0))}"
            " after each connect")


def ordered_freqs(profile: dict):
    """Labels and frequencies in LABELS order (the classifier's class order)."""
    labels = [lb for lb in LABELS if lb in profile["freqs"]]
    return labels, [float(profile["freqs"][lb]) for lb in labels]
