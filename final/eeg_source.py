"""
EEG source for the final project: all channels, a global sample counter,
LSL timestamps and optional recording with event markers.

core/lsl_receiver.py keeps only a short window of selected channels, which is
enough for the midterm but not for recording calibration data, so this module
reads the LSL stream itself. In mock mode it synthesises Cygnus-like EEG whose
SSVEP / alpha content follows `mock_freq` / `mock_eyes_closed`, so the whole
pipeline (record -> calibrate -> drive) can be tested without a headset.
"""

import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from .config import CYGNUS_CHANNELS

try:
    from pylsl import StreamInlet, local_clock, proc_clocksync, proc_dejitter, resolve_streams
    HAS_PYLSL = True
except ImportError:  # pragma: no cover
    HAS_PYLSL = False
    local_clock = time.perf_counter


class EEGSource:
    def __init__(self, stream_name: Optional[str] = None, mock: bool = False,
                 buffer_s: float = 12.0, mock_fs: int = 1000, resolve_timeout_s: float = 10.0):
        self.mock = mock
        self.inlet = None
        if mock:
            self.fs = mock_fs
            self.ch_names: List[str] = list(CYGNUS_CHANNELS)
            print(f"[INFO] [EEGSource] Mock EEG: {len(self.ch_names)} ch @ {self.fs} Hz")
        else:
            self._connect(stream_name, resolve_timeout_s)

        self.n_ch = len(self.ch_names)
        self.buf_len = int(buffer_s * self.fs)
        self.buf = np.zeros((self.n_ch, self.buf_len), dtype=np.float32)
        self.n_total = 0                 # samples received since start
        self.last_ts = 0.0               # LSL timestamp of the newest sample
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None

        # Recording
        self._rec_chunks: Optional[list] = None
        self._rec_ts: Optional[list] = None
        self.markers: List[Tuple[float, str]] = []

        # Mock "intent" (what the simulated user is doing)
        self.mock_freq: Optional[float] = None
        self.mock_eyes_closed = False
        self.mock_ssvep_uv = 2.5         # SSVEP amplitude vs ~10 uV background
        # Mock artifacts for the hybrid (EMG/EOG) controls, scheduled by mock_clench / mock_blinks.
        # They use their own RNG and add nothing while no event is active, so the SSVEP/alpha
        # simulation above is unchanged.
        self._art: List[dict] = []
        self._art_lock = threading.Lock()
        self._art_rng = np.random.default_rng()

    # ------------------------------------------------------------------ setup
    def _connect(self, stream_name: Optional[str], timeout_s: float):
        if not HAS_PYLSL:
            raise RuntimeError("pylsl is not installed (uv pip install -r requirements.txt)")
        print("[INFO] [EEGSource] Searching for LSL EEG stream ...")
        deadline = time.time() + timeout_s
        target = None
        while time.time() < deadline and target is None:
            streams = [s for s in resolve_streams(wait_time=1.5) if s.nominal_srate() > 0]
            for s in streams:
                print(f"  - {s.name()} | type={s.type()} | {s.nominal_srate():.0f} Hz | {s.channel_count()} ch")
            if stream_name:
                target = next((s for s in streams if stream_name.lower() in s.name().lower()
                               or stream_name.lower() in s.type().lower()), None)
            else:
                target = next((s for s in streams if s.type().upper() == "EEG"), None) or \
                         (streams[0] if streams else None)
        if target is None:
            raise RuntimeError("No continuous LSL stream found. Is Cygnus streaming? (or use --mock-eeg)")

        self.inlet = StreamInlet(target, max_buflen=30, processing_flags=proc_clocksync | proc_dejitter)
        info = self.inlet.info()
        self.fs = int(round(info.nominal_srate()))
        names = []
        ch = info.desc().child("channels").child("channel")
        while not ch.empty():
            names.append(ch.child_value("label"))
            ch = ch.next_sibling()
        n = info.channel_count()
        if len(names) != n or not all(names):
            names = list(CYGNUS_CHANNELS) if n == len(CYGNUS_CHANNELS) else [f"ch{i}" for i in range(n)]
            print("[WARN] [EEGSource] Stream has no channel labels; assuming", names)
        self.ch_names = names
        print(f"[OK] [EEGSource] Locked '{info.name()}' ({self.fs} Hz): {', '.join(names)}")

    def start(self) -> "EEGSource":
        self.running = True
        target = self._mock_worker if self.mock else self._lsl_worker
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.inlet is not None:
            try:
                self.inlet.close_stream()
            except Exception:
                pass

    # ---------------------------------------------------------------- workers
    def _push(self, chunk: np.ndarray, ts: np.ndarray):
        """chunk: (n_ch, k) float32, ts: (k,) LSL timestamps."""
        k = chunk.shape[1]
        with self.lock:
            if k >= self.buf_len:
                self.buf[:] = chunk[:, -self.buf_len:]
            else:
                self.buf[:, :-k] = self.buf[:, k:]
                self.buf[:, -k:] = chunk
            self.n_total += k
            self.last_ts = float(ts[-1])
            if self._rec_chunks is not None:
                self._rec_chunks.append(chunk.copy())
                self._rec_ts.append(np.asarray(ts, dtype=np.float64))

    def _lsl_worker(self):
        while self.running:
            try:
                samples, ts = self.inlet.pull_chunk(timeout=0.05, max_samples=256)
            except Exception as e:
                print(f"\n[WARN] [EEGSource] pull_chunk failed: {e}")
                time.sleep(0.05)
                continue
            if samples:
                self._push(np.asarray(samples, dtype=np.float32).T, np.asarray(ts))
            else:
                time.sleep(0.003)

    def _mock_worker(self):
        fs, n_ch = self.fs, self.n_ch
        rng = np.random.default_rng()
        idx = {name: i for i, name in enumerate(self.ch_names)}
        offsets = np.array([-61000, 375000, 375000, 375000, -52000, -48000, -55000, -50000],
                           dtype=np.float64)[:n_ch]
        railed = [idx[c] for c in ("Fp2", "T7", "T8") if c in idx]   # as in the real recording
        occ_gain = {"O1": 1.0, "O2": 1.0, "Pz": 0.7}
        ar_zi = np.zeros((n_ch, 1))
        t0 = local_clock()
        made = 0
        while self.running:
            due = int((local_clock() - t0) * fs) - made
            if due < 10:
                time.sleep(0.005)
                continue
            n = np.arange(made, made + due)
            t = n / fs
            # 1/f-ish background (~10 uV) + 60 Hz mains
            white = rng.normal(0, 3.0, size=(n_ch, due))
            bg, ar_zi = lfilter([1.0], [1.0, -0.95], white, axis=1, zi=ar_zi)
            x = bg + 4.0 * np.sin(2 * np.pi * 60.0 * t)
            alpha_amp = 15.0 if self.mock_eyes_closed else 2.0
            f = self.mock_freq
            for name, g in occ_gain.items():
                if name not in idx:
                    continue
                i = idx[name]
                x[i] += g * alpha_amp * np.sin(2 * np.pi * 10.0 * t + i)
                if f and not self.mock_eyes_closed:
                    a = g * self.mock_ssvep_uv
                    x[i] += a * np.sin(2 * np.pi * f * t + 0.3 * i) + 0.5 * a * np.sin(4 * np.pi * f * t + 0.6 * i)
            if self._art:
                x += self._mock_artifacts(made, due, idx)
            x += offsets[:, None]
            x[railed] = 375000.0
            self._push(x.astype(np.float32), t0 + t)
            made += due

    # ------------------------------------------------- mock artifacts (hybrid)
    # Channel gains of the simulated artifacts (railed channels are overwritten anyway).
    CLENCH_GAIN = {"Fp1": 1.0, "Fz": 0.8, "O1": 0.5, "O2": 0.5, "Pz": 0.5}
    BLINK_GAIN = {"Fp1": 1.0, "Fz": 0.25, "O1": 0.02, "O2": 0.02, "Pz": 0.05}

    def _schedule(self, ev: dict, lead_s: float) -> dict:
        start = self.n_total + int(lead_s * self.fs)
        ev = {**ev, "start": start, "end": start + int(ev["dur_s"] * self.fs)}
        with self._art_lock:
            self._art.append(ev)
        return ev

    def mock_clench(self, dur_s: float = 0.6, uv: float = 25.0, lead_s: float = 0.05) -> Tuple[int, int]:
        """Jaw clench: broadband EMG burst (std `uv` on Fp1). Returns (start, end) sample index."""
        ev = self._schedule({"kind": "emg", "dur_s": dur_s, "uv": uv}, lead_s)
        return ev["start"], ev["end"]

    def mock_clenches(self, n: int = 1, dur_s: Tuple[float, float] = (0.4, 0.6),
                      gap_s: Tuple[float, float] = (0.3, 0.5), uv: Tuple[float, float] = (18.0, 30.0),
                      lead_s: float = 0.05) -> Tuple[int, int]:
        """n clenches with random length and relax gaps (end -> next start). Returns (first start, last end)."""
        rng, t, first, last = self._art_rng, lead_s, None, None
        for k in range(n):
            d = rng.uniform(*dur_s)
            ev = self._schedule({"kind": "emg", "dur_s": d, "uv": rng.uniform(*uv)}, t)
            first = ev["start"] if first is None else first
            last = ev["end"]
            t += d + rng.uniform(*gap_s)
        return first, last

    def mock_blinks(self, n: int = 1, gap_s: Tuple[float, float] = (0.3, 0.45),
                    uv: Tuple[float, float] = (120.0, 190.0), lead_s: float = 0.05) -> Tuple[int, int]:
        """n blinks (positive Fp1 peaks, ~140 ms wide) with random gaps between peaks.
        Returns (first blink start, last blink end) sample index."""
        rng, t, first, last = self._art_rng, lead_s, None, None
        for k in range(n):
            if k:
                t += rng.uniform(*gap_s)
            ev = self._schedule({"kind": "blink", "dur_s": 0.5, "uv": rng.uniform(*uv)}, t)
            first = ev["start"] if first is None else first
            last = ev["start"] + int(0.4 * self.fs)                  # peak + 150 ms: blink is over
        return first, last

    def mock_long_blink(self, dur_s: float = 1.0, uv: Tuple[float, float] = (90.0, 150.0),
                        lead_s: float = 0.05) -> Tuple[int, int]:
        """Eyes held shut for dur_s: Fp1 rises like a blink (0.1 s), stays up, falls on opening.
        Returns (start, end) sample index."""
        ev = self._schedule({"kind": "shut", "dur_s": dur_s + 0.1, "uv": self._art_rng.uniform(*uv)}, lead_s)
        return ev["start"], ev["end"]

    def mock_eyes_shut(self, dur_s: float = 2.5, uv: Tuple[float, float] = (90.0, 150.0),
                       alpha_uv: float = 13.0, lead_s: float = 0.05) -> Tuple[int, int]:
        """Eyes closed for dur_s: the Fp1 step of mock_long_blink plus 10 Hz alpha on O1 / O2 / Pz,
        rising from 0.3 s after closing (0.3 s ramp) until the eyes open. Returns (start, end)."""
        s, e = self.mock_long_blink(dur_s, uv, lead_s)
        if dur_s > 0.4:
            self._schedule({"kind": "alpha", "dur_s": dur_s - 0.3, "uv": alpha_uv}, lead_s + 0.3)
        return s, e

    def _mock_artifacts(self, made: int, due: int, idx: dict) -> np.ndarray:
        out = np.zeros((self.n_ch, due))
        n = np.arange(made, made + due)
        with self._art_lock:
            events = [e for e in self._art if e["end"] > made]
            self._art = events
        for e in events:
            m = (n >= e["start"]) & (n < e["end"])
            if not m.any():
                continue
            tt = (n[m] - e["start"]) / self.fs                       # time since event start
            if e["kind"] == "blink":                                # Gaussian, sigma 60 ms, peak at 0.25 s
                shape = e["uv"] * np.exp(-0.5 * ((tt - 0.25) / 0.06) ** 2)
                for name, g in self.BLINK_GAIN.items():
                    if name in idx:
                        out[idx[name], m] += g * shape
            elif e["kind"] == "alpha":                              # 10 Hz on the occipital channels
                env = np.clip(np.minimum(tt, e["dur_s"] - tt) / 0.3, 0.0, 1.0)
                tabs = n[m] / self.fs
                for name, g in {"O1": 1.0, "O2": 1.0, "Pz": 0.7}.items():
                    if name in idx:
                        out[idx[name], m] += g * e["uv"] * env * np.sin(2 * np.pi * 10.0 * tabs + idx[name])
            elif e["kind"] == "shut":                               # plateau with 0.1 s raised-cosine edges
                d = e["dur_s"]
                edge = np.clip(np.minimum(tt, d - tt) / 0.1, 0.0, 1.0)
                shape = e["uv"] * 0.5 * (1 - np.cos(np.pi * edge))
                for name, g in self.BLINK_GAIN.items():
                    if name in idx:
                        out[idx[name], m] += g * shape
            else:                                                   # white EMG with 50 ms ramps,
                env = np.clip(np.minimum(tt, e["dur_s"] - tt) / 0.05, 0.0, 1.0)   # independent per channel
                for name, g in self.CLENCH_GAIN.items():
                    if name in idx:
                        out[idx[name], m] += g * e["uv"] * env * self._art_rng.normal(0, 1, size=tt.size)
        return out

    # ----------------------------------------------------------------- access
    def channel_index(self, names: Sequence[str]) -> List[int]:
        missing = [n for n in names if n not in self.ch_names]
        if missing:
            raise ValueError(f"Channels {missing} not in stream {self.ch_names}")
        return [self.ch_names.index(n) for n in names]

    def latest(self, n_samples: int, ch_idx: Optional[Sequence[int]] = None):
        """Return (data[C, n_samples] float64, global index of newest sample) or (None, -1)."""
        with self.lock:
            if self.n_total < n_samples:
                return None, -1
            data = self.buf[:, -n_samples:] if ch_idx is None else self.buf[list(ch_idx), -n_samples:]
            return data.astype(np.float64), self.n_total - 1

    # -------------------------------------------------------------- recording
    def start_recording(self):
        with self.lock:
            self._rec_chunks, self._rec_ts = [], []
            self.markers = []

    def add_marker(self, label: str, t: Optional[float] = None):
        self.markers.append((local_clock() if t is None else t, label))

    def stop_recording(self, path: Path, meta: Optional[dict] = None) -> Path:
        with self.lock:
            chunks, ts = self._rec_chunks, self._rec_ts
            self._rec_chunks = self._rec_ts = None
        if not chunks:
            raise RuntimeError("Nothing was recorded")
        data = np.concatenate(chunks, axis=1)
        stamps = np.concatenate(ts)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        import json
        np.savez_compressed(
            path, data=data, timestamps=stamps, fs=self.fs,
            ch_names=np.array(self.ch_names),
            marker_times=np.array([m[0] for m in self.markers], dtype=np.float64),
            marker_labels=np.array([m[1] for m in self.markers]),
            meta=json.dumps(meta or {}),
        )
        return path


def now() -> float:
    """Clock shared with LSL timestamps (use for markers)."""
    return local_clock()
