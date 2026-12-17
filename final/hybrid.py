"""
Hybrid controls: jaw clench (EMG) combos, optionally blink combos (EOG on Fp1).

Default (profile hybrid.turns_by = "clench", 12/11): clench once = FORWARD, twice =
LEFT, three times = RIGHT, hold >= pause_hold_s = pause / resume; blinks are ignored.
turns_by = "blink": clench = FORWARD, blink twice = LEFT, long blink (eyes shut
>= long_blink_s) = RIGHT. The triple blink (12/15: missed or merged blinks made it unreliable)
is replaced by the long blink; a profile can map "blink3" again and set "blink_long" to "".
turns_by = "mixed" (12/15): clench once OR alpha (eyes closed) = FORWARD, clench twice =
RIGHT, blink twice = LEFT (mapping: hybrid.mixed_actions). Clench combos and blink combos
both run; the long-blink check still runs (eye closures are not blinks) but sends nothing.

  clench  : the 2nd-largest per-channel RMS in the EMG band (30-200 Hz, 60 Hz
            harmonics notched) over the usable channels - i.e. at least two
            channels agree, so one noisy electrode cannot step the car - stays
            above clench_uv for clench_min_s
            -> one event, then the level must drop for clench_release_s before
            the next clench counts. With pause_hold_s set (default 1.5 s), a clench
            held that long is the pause gesture ("clench_hold": toggles armed, no
            step) and an ordinary clench fires on release instead.
  combos  : (turns_by "clench") clenches with a relax gap < clench_combo_gap_s form a
            combo "clench<n>", sent at once at the largest mapped count (3), else
            once the gap has passed (see ClenchCombo).
  blinks  : starter_car.BlinkDetector (reused unchanged) finds blink peaks on Fp1;
            blinks closer than combo_gap_s form a combo; the combo is closed once
            no further blink can still arrive - or at once when it reaches the
            largest mapped count (3) - and reported as "blink<n>" (see BlinkCombo).
            Blinks near EMG activity (a clench smears into Fp1) are ignored.
  long    : (12/15) LongBlink: the blink channel, smoothed over 0.1 s, stays more than
            long_blink_uv (default 0.5 x blink_uv) above its level of 1-3 s earlier for
            long_blink_s (0.8 s) -> "blink_long", sent at once (eyes still shut). A blink is a
            0.1-0.4 s peak, so the two cannot be confused; blink peaks inside a held closure are
            not counted, and a long blink cancels the open blink combo.
  alpha   : (12/15) AlphaDetector: alpha (8-13 Hz) / 4-30 Hz power on O1 / O2 over the newest
            alpha_win_s (1 s) above alpha_ratio for alpha_hold_s -> "alpha" (once per eye
            closure: the ratio must fall back for alpha_release_s before the next one).

The same HybridDetector runs online (HybridController) and offline (replay(),
used by hybrid_calibrate), so calibration measures exactly what the car does.
"""

import collections
import csv
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from starter_car import ARTIFACT_UV, EDGE_GUARD_S, BlinkDetector   # teammate's detector, imported unchanged
from final.ssvep import Decider, SSVEPClassifier, alpha_ratio, baseline_vector

CLENCH_WIN_S = 1.0      # filter input (long enough for the 60 Hz notch transient to die out)
CLENCH_RMS_S = 0.1      # RMS over the newest 100 ms
BLINK_WIN_S = 1.5
LONG_WIN_S = 3.0        # LongBlink window: rough level = median of its first LONG_BASE_S, then
LONG_BASE_S = 1.0       # the level = median of LONG_PRE_S ending 0.1 s before the run started
LONG_PRE_S = 0.5        # (slow drift must not lift the signal over the threshold)
LONG_SMOOTH_S = 0.1     # moving average (removes EMG / line noise, keeps the eyelid step)
LONG_RUN_MIN_S = 0.45   # a run above the level this long is an eye closure, never a blink (<= 0.4 s wide)
LONG_RELEASE_S = 0.3    # below the level this long before the next long blink can count


class ClenchDetector:
    def __init__(self, fs: int, hp: dict, line_hz: float = 60.0, on_release: bool = False):
        self.fs = fs
        lo, hi = hp["clench_band"]
        hi = min(hi, 0.45 * fs)
        sos = [butter(4, [lo, hi], btype="band", fs=fs, output="sos")]
        k = 1
        while k * line_hz < hi:
            if k * line_hz > lo:
                sos.append(tf2sos(*iirnotch(k * line_hz, 30.0, fs)))
            k += 1
        self.sos = np.vstack(sos)
        self.n_win, self.n_rms = int(CLENCH_WIN_S * fs), int(CLENCH_RMS_S * fs)
        self.thr = hp["clench_uv"]
        self.n_min = int(hp["clench_min_s"] * fs)
        self.n_release = int(hp["clench_release_s"] * fs)
        self.n_throttle = int(float(hp.get("throttle_hold_s") or 0.0) * fs)  # >0: long clench = continuous throttle
        self.n_hold = 0 if self.n_throttle else int(float(hp.get("pause_hold_s") or 0.0) * fs)  # 0 = no pause gesture
        # fire on release: needed to tell a clench from a hold / throttle, and to count clench combos
        self.on_release = bool(self.n_hold) or bool(self.n_throttle) or on_release
        self.last_hit: Optional[Tuple[int, int]] = None   # (start, drop) sample of the last "clench"
        self.active_since: Optional[int] = None
        self.below_since: Optional[int] = None
        self.fired = False
        self.throttling = False
        self.last_end = 0

    def envelope(self, x: np.ndarray) -> float:
        """x: (C, >= n_win) usable channels in uV -> 2nd-largest in-band RMS (uV)."""
        x = x[:, -self.n_win:]
        y = sosfilt(self.sos, x - x.mean(axis=1, keepdims=True), axis=1)[:, -self.n_rms:]
        rms = np.sort(np.sqrt(np.mean(y ** 2, axis=1)))
        return float(rms[-2] if rms.size >= 2 else rms[-1])

    def update(self, env: float, end: int) -> Optional[str]:
        """
        Feed one envelope value (newest sample index `end`). Returns "clench" once per clench,
        "clench_hold" once per hold of >= pause_hold_s (the pause gesture), else None.
        Without a pause gesture a clench fires as soon as it lasted clench_min_s. With one, a
        clench can only be told from a hold when it ends, so it fires on release (level below
        the threshold for clench_release_s); a hold never also fires "clench".
        """
        self.last_end = end
        if env >= self.thr:
            self.below_since = None
            if self.active_since is None:
                self.active_since = end
            dur = end - self.active_since
            if self.on_release:
                if self.n_throttle and not self.fired and dur >= self.n_throttle:
                    self.fired = True
                    self.throttling = True
                    return "clench_throttle_start"
                if self.n_hold and not self.fired and dur >= self.n_hold:
                    self.fired = True
                    return "clench_hold"
            elif not self.fired and dur >= self.n_min:
                self.fired = True
                return "clench"
        elif self.active_since is not None:
            if self.below_since is None:
                self.below_since = end
            if end - self.below_since >= self.n_release:
                if self.throttling:
                    self.throttling = False
                    self.active_since, self.below_since, self.fired = None, None, False
                    return "clench_throttle_stop"
                long_enough = self.below_since - self.active_since >= self.n_min
                fire = self.on_release and not self.fired and long_enough
                if fire:
                    self.last_hit = (self.active_since, self.below_since)
                self.active_since, self.below_since, self.fired = None, None, False
                if fire:
                    return "clench"
        return None

    def hold_s(self, fs: int) -> float:
        """Seconds the current clench has lasted (0 when none)."""
        return 0.0 if self.active_since is None or self.below_since is not None \
            else (self.last_end - self.active_since) / fs


def turns_by(hp: dict) -> str:
    """"clench" (default: clench x2 / x3 turn, blinks ignored), "blink" (blink combos turn) or
    "mixed" (clench / alpha = forward, clench x2 = right, blink x2 = left)."""
    by = hp.get("turns_by", "clench")
    return by if by in ("blink", "mixed") else "clench"


def clench_combos(hp: dict) -> bool:
    """Clenches are counted into combos (clench2, clench3 ...)."""
    return turns_by(hp) in ("clench", "mixed")


def uses_blinks(hp: dict) -> bool:
    """Blink events are passed on."""
    return turns_by(hp) in ("blink", "mixed")


def mode_actions(hp: dict) -> Dict[str, str]:
    """The event -> label table of this turns_by (all entries, "" = no action)."""
    if turns_by(hp) == "mixed":
        return dict(hp.get("mixed_actions") or {"clench": "forward", "alpha": "forward",
                                                "clench2": "right", "blink2": "left"})
    return dict(hp.get("actions", {}))


def max_clench_combo(hp: dict) -> int:
    """Largest clench count with an action ("clench3": "right" -> 3); 1 = single clench only."""
    ns = [int(k[6:]) for k, v in mode_actions(hp).items() if v and k.startswith("clench") and k[6:].isdigit()]
    return max(ns, default=1)


def clench_name(n: int) -> str:
    return "clench" if n == 1 else f"clench{n}"


class ClenchCombo:
    """Clench events -> combos (turns_by = "clench"): clench once = "clench", twice = "clench2", ...

    Clenches whose relax gap (release of one -> start of the next) is below clench_combo_gap_s
    form one combo. A combo is sent at once when it reaches the largest mapped count (3);
    otherwise once the gap has passed with no new clench under way - so a single clench
    waits clench_combo_gap_s after its release. A hold (pause gesture) cancels the open
    combo and only toggles pause. Clenches that start within clench_combo_gap_s of a full
    combo (a 4th, 5th ...) are reported as "clench_extra" (no action; the screen warns): a
    single clench has an action, so it cannot be told from a new combo that came too soon.
    The operator therefore pauses >= clench_combo_gap_s between any two commands.
    """

    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.n_gap = int(float(hp.get("clench_combo_gap_s", 0.8)) * fs)
        self.max_n = max_clench_combo(hp)
        self.hits: List[Tuple[int, int]] = []      # (start, drop) of the clenches in the open combo
        self.chained = False                       # this combo began right after a full combo
        self.last_full: Optional[int] = None       # drop of the last clench of the latest full / extra combo
        self.cancelled_t = -1                      # sample of the last combo cancelled by a hold

    def _close(self, end: int, done: list):
        n = len(self.hits)
        name = "clench_extra" if self.chained else clench_name(n)
        if self.chained:
            self.last_full = self.hits[-1][1]
        done.append((name, end))
        self.hits, self.chained = [], False

    def update(self, ev: Optional[str], end: int, det: ClenchDetector) -> list:
        """ev: the ClenchDetector event of this update (or None). Returns [(event, sample)]."""
        done = []
        if ev in ("clench_hold", "clench_throttle_start", "clench_throttle_stop"):
            if self.hits:
                self.cancelled_t = end
            self.hits, self.chained = [], False
            done.append((ev, end))
            return done
        if ev == "clench" and det.last_hit is not None:
            start, drop = det.last_hit
            if self.hits and start - self.hits[-1][1] > self.n_gap:
                self._close(end, done)
            if not self.hits:
                self.chained = self.last_full is not None and start - self.last_full <= self.n_gap
            self.hits.append((start, drop))
            if not self.chained and len(self.hits) >= self.max_n:     # largest command: send now
                self.last_full = drop
                done.append((clench_name(len(self.hits)), end))
                self.hits = []
                return done
        if self.hits:
            last_drop = self.hits[-1][1]
            next_started = det.active_since is not None and det.active_since - last_drop <= self.n_gap
            if not next_started and end - last_drop > self.n_gap:
                self._close(end, done)
        return done


class LongBlink:
    """Eyes held shut -> "blink_long" (12/15, replaces the triple blink).

    The blink channel (polarity as for blinks), averaged over LONG_SMOOTH_S, is compared with
    its level just before the eyes closed: the median of the LONG_PRE_S ending 0.1 s before the
    run above the threshold began (found first against the median of the window's first LONG_BASE_S). Staying more than long_blink_uv above that level for long_blink_s fires once; the
    level must then drop for LONG_RELEASE_S before the next one counts.
    For the blink combo: covers(g) = a peak at sample g lies inside an eye closure (a run above
    the level of >= LONG_RUN_MIN_S: not a blink); pending(g) = g lies in a run that is still going
    on and shorter than that (wait: a slow blink ends soon, a closure goes on).
    """

    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.polarity = hp.get("blink_polarity", 1)
        self.thr = float(hp.get("long_blink_uv") or 0.5 * hp["blink_uv"])
        self.n_min = int(float(hp.get("long_blink_s", 0.8)) * fs)
        self.n_win, self.n_base, self.n_pre = int(LONG_WIN_S * fs), int(LONG_BASE_S * fs), int(LONG_PRE_S * fs)
        self.n_smooth = max(1, int(LONG_SMOOTH_S * fs))
        self.n_run_min, self.n_release = int(LONG_RUN_MIN_S * fs), int(LONG_RELEASE_S * fs)
        self.run: Optional[Tuple[int, int]] = None        # (first, last) sample of the current run above thr
        self.closures: collections.deque = collections.deque(maxlen=8)   # finished runs >= LONG_RUN_MIN_S
        self.fired = False
        self.below_since: Optional[int] = None
        self.level = 0.0                                  # newest smoothed value above the level (display)

    def covers(self, g: int) -> bool:
        guard = int(0.1 * self.fs)
        runs = list(self.closures)
        if self.run is not None:
            runs.append(self.run)
        return any(a - guard <= g <= b + 2 * guard and b - a >= self.n_run_min for a, b in runs)

    def pending(self, g: int) -> bool:
        return self.run is not None and self.run[0] - int(0.1 * self.fs) <= g and not self.covers(g)

    def update(self, x: np.ndarray, end: int, emg_near: Callable[[int, int], bool]) -> bool:
        """x: (>= n_win,) raw blink channel (uV), newest sample `end`. True once per long blink."""
        x = self.polarity * np.asarray(x[-self.n_win:], dtype=np.float64)
        base = float(np.median(x[:self.n_base]))
        c = np.cumsum(np.concatenate(([0.0], x - base)))
        y = (c[self.n_smooth:] - c[:-self.n_smooth]) / self.n_smooth          # newest value = y[-1]
        if np.max(np.abs(y)) > ARTIFACT_UV:                                   # motion / loose contact
            self.run, self.fired, self.level = None, True, 0.0
            return False
        trailing = lambda a: int(np.argmin(a[::-1])) if not a.all() else a.size   # noqa: E731
        above = y > self.thr
        if above[-1]:                                                         # re-level on the 0.5 s before it
            pre_end = y.size - trailing(above) - int(0.1 * self.fs)
            if pre_end - self.n_pre >= 0:
                y = y - float(np.median(y[pre_end - self.n_pre:pre_end]))
                above = y > self.thr
        self.level = float(y[-1])
        if above[-1]:
            k = trailing(above)
            self.run = (end - k + 1, end)
            self.below_since = None
        else:
            if self.run is not None:
                if self.run[1] - self.run[0] >= self.n_run_min:
                    self.closures.append(self.run)
                self.run = None
            if self.below_since is None:
                self.below_since = end
            if self.fired and end - self.below_since >= self.n_release:
                self.fired = False
            return False
        a, b = self.run
        if not self.fired and b - a + 1 >= self.n_min:
            self.fired = True
            return not emg_near(a, b)                     # a clench smears into Fp1: not a long blink
        return False


def active_actions(hp: dict, turns: str = "blink") -> Dict[str, str]:
    """Event -> label in use. turns "ssvep" (mode B): only the single clench (SSVEP turns);
    otherwise turns_by "clench" drops the blink events, turns_by "blink" the clench combos,
    turns_by "mixed" uses mixed_actions as they are."""
    acts = {k: v for k, v in mode_actions(hp).items() if v}
    combo = lambda k: k.startswith("clench") and k[6:].isdigit()     # noqa: E731  clench2, clench3 ...
    if turns == "ssvep":
        return {k: v for k, v in acts.items() if not k.startswith("blink") and not combo(k)}
    if turns_by(hp) == "mixed":
        return acts
    if turns_by(hp) == "clench":
        return {k: v for k, v in acts.items() if not k.startswith("blink")}
    return {k: v for k, v in acts.items() if not combo(k)}


def max_combo(hp: dict) -> int:
    """Largest blink count that has an action ("blink3": "right" -> 3); 0 = none."""
    ns = [int(k[5:]) for k, v in mode_actions(hp).items() if v and k.startswith("blink") and k[5:].isdigit()]
    return max(ns, default=0)


class AlphaDetector:
    """Eyes closed -> alpha on O1 / O2 -> "alpha" (12/15, a second FORWARD next to the clench).

    alpha_ratio() (8-13 Hz / 4-30 Hz power, mean over the usable alpha channels) over the newest
    alpha_win_s. Above hp["alpha_ratio"] for alpha_hold_s -> one event; then it must stay below
    for alpha_release_s (eyes open again) before the next one counts.
    """

    def __init__(self, fs: int, ch_names: Sequence[str], hp: dict):
        self.fs = fs
        names = list(ch_names)
        self.rows = [names.index(c) for c in hp.get("alpha_channels", ("O1", "O2")) if c in names]
        self.n_win = int(float(hp.get("alpha_win_s", 1.0)) * fs)
        self.thr = float(hp.get("alpha_ratio", 0.6))
        self.n_hold = int(float(hp.get("alpha_hold_s", 0.3)) * fs)
        self.n_release = int(float(hp.get("alpha_release_s", 0.5)) * fs)
        self.ratio = 0.0
        self.above_since: Optional[int] = None
        self.below_since: Optional[int] = None
        self.fired = False

    def update(self, raw: np.ndarray, end: int, valid: np.ndarray) -> bool:
        """raw: (all channels, >= n_win) uV. True once per eye closure."""
        rows = [r for r in self.rows if valid[r]]
        if not rows:
            self.ratio, self.above_since = 0.0, None
            return False
        self.ratio = alpha_ratio(raw[rows, -self.n_win:], self.fs)
        if self.ratio >= self.thr:
            self.below_since = None
            if self.above_since is None:
                self.above_since = end
            if not self.fired and end - self.above_since >= self.n_hold:
                self.fired = True
                return True
        else:
            self.above_since = None
            if self.below_since is None:
                self.below_since = end
            if self.fired and end - self.below_since >= self.n_release:
                self.fired = False
        return False


class BlinkCombo:
    """Blink peaks -> combos.

    A combo ends when no further blink can arrive within combo_gap_s, or at once
    when it reaches the largest mapped count (max_n, normally 3): commands given
    back to back cannot merge into one unmapped combo (e.g. 3 x triple -> blink9).
    After an early close, blinks within combo_lock_s are dropped. A combo that
    follows a max-size combo without a pause and has no action of its own (the
    operator blinked 4 times) is reported as "blink_extra" so the screen can warn.
    """

    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.det = BlinkDetector(fs, hp["blink_uv"], hp.get("blink_polarity", 1))
        self.n_win = int(BLINK_WIN_S * fs)
        self.n_gap = int(hp["combo_gap_s"] * fs)
        # a blink is reported EDGE_GUARD_S after its peak (+ one update): only then is a combo complete
        self.n_close = int((hp["combo_gap_s"] + EDGE_GUARD_S + 0.1) * fs)
        self.max_n = max_combo(hp)
        self.mapped = {int(k[5:]) for k, v in mode_actions(hp).items()
                       if v and k.startswith("blink") and k[5:].isdigit()}
        self.n_lock = int(hp.get("combo_lock_s", 0.25) * fs)
        self.lock_until = -1               # sample index: blinks up to here are dropped
        self.last_full = None              # last blink of the latest max-size combo
        self.chained = False               # current combo began right after a max-size combo
        self.blinks: List[int] = []
        self.held: List[Tuple[int, float]] = []   # blinks waiting for hold(g) to clear

    def cancel(self):
        """A long blink: the blinks of the open combo were part of it (or are superseded)."""
        self.blinks, self.chained = [], False

    def _close(self, done: list):
        n = len(self.blinks)
        name = "blink_extra" if self.chained and n not in self.mapped else f"blink{n}"
        done.append((name, self.blinks[-1]))
        self.blinks, self.chained = [], False

    def update(self, fp1: np.ndarray, end: int, suppressed: Callable[[int], bool],
               hold: Callable[[int], bool] = lambda g: False):
        """fp1: (1, >= n_win). Returns (accepted blinks [(sample, uV)], ignored blinks,
        finished combos [(event name, last_sample)]). hold(g) True: decide on that blink later."""
        new = self.det.update(fp1[:, -self.n_win:], end)
        kept, ignored, done = [], [], []
        cand, self.held = sorted(self.held + new), []
        for g, h in cand:
            if self.held or hold(g):                               # keep the order of the blinks
                self.held.append((g, h))
                continue
            if suppressed(g):
                ignored.append((g, h))
                continue
            if g <= self.lock_until:                                # right after a 3-blink command
                ignored.append((g, h))
                done.append(("blink_extra", g))
                continue
            if self.blinks and g - self.blinks[-1] > self.n_gap:
                self._close(done)
            if not self.blinks:
                self.chained = self.last_full is not None and g - self.last_full <= self.n_gap
            self.blinks.append(g)
            kept.append((g, h))
            if self.max_n and len(self.blinks) >= self.max_n:      # largest command: send now
                self.last_full = g
                self.lock_until = g + self.n_lock
                self._close(done)
        if self.blinks and not self.held and end - self.blinks[-1] > self.n_close:
            self._close(done)
        return kept, ignored, done


class HybridDetector:
    """All channels in, events out: [("clench" / "clench<n>" / "clench_hold" / "blink<n>" / "blink_long" /
    "alpha", sample)].

    clench_combos (default: profile turns_by "clench" / "mixed"): clenches are counted into combos
    (ClenchCombo); otherwise single clenches. blinks (default: turns_by "blink" / "mixed"): blink
    combos and the long blink are passed on (a long blink only if it has an action); otherwise
    dropped. "alpha" is detected only where it has an action (mixed_actions).
    """

    def __init__(self, fs: int, ch_names: Sequence[str], hp: dict, clench_combos: Optional[bool] = None,
                 blinks: Optional[bool] = None):
        self.fs, self.hp = fs, hp
        if clench_combos is None:
            clench_combos = globals()["clench_combos"](hp)
        self.blinks = (not clench_combos or turns_by(hp) == "mixed") if blinks is None else blinks
        self.emit_long = bool(mode_actions(hp).get("blink_long"))
        self.emit_alpha = bool(mode_actions(hp).get("alpha"))       # alpha only where it has an action
        self.clench = ClenchDetector(fs, hp, on_release=clench_combos)
        self.ccombo = ClenchCombo(fs, hp) if clench_combos else None
        self.combo = BlinkCombo(fs, hp)
        self.long = LongBlink(fs, hp)
        self.alpha = AlphaDetector(fs, ch_names, hp)
        self.blink_row = list(ch_names).index(hp["blink_channel"])
        self.n_need = max(self.clench.n_win, self.combo.n_win, self.long.n_win, self.alpha.n_win)
        self.n_guard = int(hp["blink_guard_s"] * fs)
        self.emg_hist = collections.deque()          # (sample, env) of the last few seconds
        self.env = 0.0
        self.valid = np.ones(len(ch_names), dtype=bool)

    def _near_emg(self, g: int) -> bool:
        level = self.hp["blink_guard_level"] * self.clench.thr
        return any(abs(s - g) <= self.n_guard + self.clench.n_rms and e >= level for s, e in self.emg_hist)

    def _emg_during(self, a: int, b: int) -> bool:
        level = self.hp["blink_guard_level"] * self.clench.thr
        pad = self.n_guard + self.clench.n_rms
        return any(a - pad <= s <= b + pad and e >= level for s, e in self.emg_hist)

    def process(self, raw: np.ndarray, end: int):
        """raw: (all channels, >= n_need) uV, newest sample index `end`.
        Returns (events, info) with info = blinks accepted / ignored for display and logs."""
        raw = raw[:, -self.n_need:]
        self.valid = SSVEPClassifier.valid_channels(raw[:, -self.clench.n_win:])
        events = []
        ev = None
        if self.valid.any():
            self.env = self.clench.envelope(raw[self.valid])
            ev = self.clench.update(self.env, end)
        elif self.clench.throttling:
            self.env = 0.0
            ev = self.clench.update(0.0, end)
        if self.ccombo is not None:
            events += self.ccombo.update(ev, end, self.clench)
        elif ev:
            events.append((ev, end))
        self.emg_hist.append((end, self.env))
        while self.emg_hist and self.emg_hist[0][0] < end - 3 * self.fs:
            self.emg_hist.popleft()
        is_long = self.long.update(raw[self.blink_row], end, self._emg_during)
        kept, ignored, done = self.combo.update(raw[[self.blink_row]], end,
                                                lambda g: self._near_emg(g) or self.long.covers(g),
                                                self.long.pending)
        if is_long:
            self.combo.cancel()
        if self.blinks:
            events += done
            if is_long and self.emit_long:
                events.append(("blink_long", end))
        if self.emit_alpha and self.alpha.update(raw, end, self.valid):
            events.append(("alpha", end))
        return events, {"blinks": kept, "ignored": ignored}


def replay(data: np.ndarray, fs: int, ch_names: Sequence[str], hp: dict, step_s: Optional[float] = None):
    """Run the online detector over a recording. Returns (events, env_samples, env_values, blinks)."""
    det = HybridDetector(fs, ch_names, hp)
    step = int((step_s or hp["update_s"]) * fs)
    events, ends, envs, blinks = [], [], [], []
    for end in range(det.n_need, data.shape[1] + 1, step):
        ev, info = det.process(data[:, end - det.n_need:end], end - 1)
        events += ev
        blinks += info["blinks"]
        ends.append(end - 1)
        envs.append(det.env)
    return events, np.array(ends), np.array(envs), blinks


class HybridController(threading.Thread):
    """EEG -> hybrid events (and optionally SSVEP turns) -> steps."""

    def __init__(self, src, prof: dict, driver, log_path: Path, turns: str = "blink"):
        super().__init__(daemon=True)
        self.src, self.prof, self.driver = src, prof, driver
        self.hp = prof["hybrid"]
        self.turns = turns
        self.det = HybridDetector(src.fs, src.ch_names, self.hp,
                                  clench_combos=turns != "ssvep" and clench_combos(self.hp),
                                  blinks=turns != "ssvep" and uses_blinks(self.hp))
        self.actions: Dict[str, str] = active_actions(self.hp, turns)
        self.ssvep = None
        if turns == "ssvep":                      # mode B: left/right by SSVEP, forward by clench
            labels = [lb for lb in ("left", "right") if lb in prof["freqs"]]
            self.ssvep_labels = labels
            self.ssvep_idx = src.channel_index(prof["channels"])
            self.ssvep = SSVEPClassifier(src.fs, [prof["freqs"][lb] for lb in labels], prof["harmonics"],
                                         prof["window_s"], prof["fbcca"])
            self.decider = Decider(labels, prof["score_threshold"], prof["margin"], prof["votes"],
                                   baseline_vector(prof, labels))
            self.ssvep_scores = np.zeros(len(labels))
        self.n_need = max(self.det.n_need, self.ssvep.n_need if self.ssvep else 0)   # samples per update
        self.armed = False
        self.running = True
        self.throttle_label = str(self.hp.get("throttle_action") or "forward")
        self.throttle_pulse_s = float(self.hp.get("throttle_pulse_s") or 0.0)
        self.throttle_pause_s = float(self.hp.get("throttle_pause_s") or 0.0)
        self.throttle_want = False
        self.last_event, self.last_event_t = "", 0.0
        self.last_blink_t = 0.0
        self.history: List[dict] = []             # every decided action (for tests / display)
        self.pending = collections.deque(maxlen=2)  # (event, label, sample, t) blocked by the previous step
        self.extra_t = 0.0                        # time of the last "blink_extra" / "clench_extra" warning
        self.extra_kind = ""
        self.mock_event = ""                      # set by the UI when a mock key is pressed (logged once)
        self.car_event = ""                       # car link lost / reconnected (logged once)
        self.can_arm: Callable[[], bool] = lambda: True   # e.g. "the car link is up"
        self.lock = threading.Lock()
        self.log_f = open(log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        self.log.writerow(["time", "sample", "clench_env", "clench_thr", "valid_ch", "blink_peak",
                           "combo_count", "event", "action", "armed", "executed"] +
                          ([f"adj_{lb}" for lb in self.ssvep_labels] if self.ssvep else []) +
                          ["mock_gaze", "mock_event", "car_event"])

    def set_armed(self, on: bool, why: str = "") -> bool:
        """Arm / disarm (SPACE, the clench-hold pause gesture, a lost car link). Disarming stops the
        car at once and drops queued commands; arming is refused while can_arm() is False."""
        if on and not self.can_arm():
            self.last_event, self.last_event_t = "CAR OFFLINE - CANNOT ARM", time.time()
            return False
        self.armed = on
        if not on:
            self.throttle_want = False
            self.pending.clear()
            self.driver.stop()
        if why:
            self.last_event, self.last_event_t = why, time.time()
        return True

    def link_lost(self, reason: str):
        """CarLink.on_lost callback: disarm, drop queued commands, log the time."""
        self.set_armed(False)
        self.car_event = f"lost: {reason}"

    def link_back(self, port: str):
        self.car_event = f"reconnected {port}"

    def run(self):
        period = self.hp["update_s"]
        ssvep_every = max(1, int(round(self.prof["update_s"] / period)))
        k = 0
        next_t = time.time()
        while self.running:
            next_t += period
            raw, end = self.src.latest(self.n_need)
            if raw is not None:
                self.step(raw, end, k % ssvep_every == 0)
                k += 1
            time.sleep(max(0.0, next_t - time.time()))

    def _blocked(self) -> bool:
        return self.driver.busy or time.time() - self.driver.last_done < self.prof["refractory_s"]

    def act(self, event: str, sample: int) -> Tuple[str, bool]:
        if event == "clench_throttle_start":
            if self.armed:
                self.throttle_want = True
                self.pending.clear()
                ex = self.driver.start_continuous(self.throttle_label, self.throttle_pulse_s,
                                                  self.throttle_pause_s)
            else:
                ex = False
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event, "label": self.throttle_label, "executed": ex})
            self.last_event = f"THROTTLE -> {self.throttle_label.upper()}" + (
                "" if ex else ("  [not armed]" if not self.armed else "  [waiting]"))
            self.last_event_t = time.time()
            return self.throttle_label, ex
        if event == "clench_throttle_stop":
            self.throttle_want = False
            self.pending.clear()
            was = getattr(self.driver, "throttling", False)
            self.driver.stop_continuous()
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event, "label": "stop", "executed": was})
            self.last_event, self.last_event_t = "THROTTLE -> STOP", time.time()
            return ("stop" if was else ""), was
        if event == "clench_hold":              # pause gesture: toggle armed, never a step
            label = "resume" if not self.armed else "pause"
            ok = self.set_armed(not self.armed, "CLENCH HOLD -> " + ("PAUSED" if label == "pause" else "ARMED"))
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event, "label": label if ok else "", "executed": False})
            return (label if ok else ""), False
        label = self.actions.get(event, "")
        executed = queued = False
        if label and self.armed and not self.throttle_want and not getattr(self.driver, "throttling", False):
            if self._blocked():                 # previous step still running: send this one right after it
                self.pending.append((event, label, sample, time.time()))
                queued = True
            else:
                executed = self.driver.execute(label)
        if event in ("blink_extra", "clench_extra"):
            self.extra_t, self.extra_kind = time.time(), event
        with self.lock:
            self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                 "event": event, "label": label, "executed": executed})
        self.last_event = f"{event} -> {label.upper() if label else '(no action)'}" + \
                          ("" if executed or not label else ("  [not armed]" if not self.armed else
                                                            ("  [queued]" if queued else
                                                             "  [car not answering]" if
                                                             time.time() - getattr(self.driver, "refused_t", 0.0) < 0.2
                                                             else "  [busy]")))
        self.last_event_t = time.time()
        return label, executed

    def flush_pending(self, end: int) -> list:
        """Send a queued command once the previous step is done (dropped after queue_s or when disarmed)."""
        rows = []
        if self.throttle_want:
            if self.armed and not getattr(self.driver, "throttling", False) and not self.driver.busy:
                ex = self.driver.start_continuous(self.throttle_label, self.throttle_pulse_s,
                                                  self.throttle_pause_s)
                if ex:
                    with self.lock:
                        self.history.append({"t": time.time(), "sample": end, "end": end,
                                             "event": "clench_throttle_start:queued",
                                             "label": self.throttle_label, "executed": True})
                    self.last_event, self.last_event_t = f"THROTTLE -> {self.throttle_label.upper()}", time.time()
                    rows.append(("clench_throttle_start:queued", self.throttle_label, True))
            return rows
        while self.pending:
            event, label, sample, t = self.pending[0]
            if not self.armed or time.time() - t > self.hp.get("queue_s", 1.5):
                self.pending.popleft()
                continue
            if self._blocked():
                break
            self.pending.popleft()
            ex = self.driver.execute(label)
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": end,
                                     "event": event + ":queued", "label": label, "executed": ex})
            self.last_event, self.last_event_t = f"{event} -> {label.upper()}", time.time()
            rows.append((event + ":queued", label, ex))
            break
        return rows

    def mock_gaze(self) -> str:
        if not getattr(self.src, "mock", False):
            return ""
        f = getattr(self.src, "mock_freq", None)
        return next((lb for lb, v in self.prof["freqs"].items() if f is not None and v == f), "none")

    def step(self, raw: np.ndarray, end: int, do_ssvep: bool):
        events, info = self.det.process(raw, end)
        if info["blinks"]:
            self.last_blink_t = time.time()
        rows = self.flush_pending(end)
        for ev, s in events:
            label, ex = self.act(ev, s)
            rows.append((ev, label, ex))
        if self.ssvep is not None and do_ssvep:
            scores, _ = self.ssvep.scores(raw[self.ssvep_idx])
            if scores is not None:
                self.ssvep_scores = self.decider.adjust(scores)
            if self._blocked() or not self.armed or self.det.clench.active_since is not None:
                self.decider.reset()            # no turns while stepping or clenching (EMG in O1/O2)
            else:
                dec = self.decider.update(scores)
                if dec:
                    ex = self.driver.execute(dec)
                    with self.lock:
                        self.history.append({"t": time.time(), "sample": end, "end": end, "event": "ssvep",
                                             "label": dec, "executed": ex})
                    self.last_event, self.last_event_t = f"ssvep -> {dec.upper()}", time.time()
                    rows.append(("ssvep", dec, ex))
        extra = [f"{v:.4f}" for v in self.ssvep_scores] if self.ssvep is not None else []
        extra += [self.mock_gaze(), self.mock_event, self.car_event]
        self.mock_event = self.car_event = ""
        for ev, label, ex in rows or [("", "", False)]:
            self.log.writerow([f"{time.time():.3f}", end, f"{self.det.env:.2f}", self.hp["clench_uv"],
                               int(self.det.valid.sum()), f"{self.det.combo.det.last_peak_uv:.1f}",
                               len(self.det.ccombo.hits) if self.det.ccombo else len(self.det.combo.blinks),
                               ev, label, int(self.armed), int(ex)] + extra)

    def close(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)
        self.log_f.close()
