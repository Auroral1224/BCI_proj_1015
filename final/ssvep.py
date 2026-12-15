"""
SSVEP detection: (filter-bank) CCA scores per target frequency, plus the
decision rule that turns a stream of scores into discrete commands.

Score of a frequency = weighted mean over sub-bands of rho^2, where rho is the
largest canonical correlation between the EEG window and sin/cos references at
that frequency and its harmonics. Scores lie in 0..1.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, detrend, filtfilt, iirnotch, sosfiltfilt

FB_BANDS = ((6.0, 45.0), (14.0, 45.0), (22.0, 45.0))
SINGLE_BAND = ((6.0, 45.0),)

# Windows whose channel exceeds this peak-to-peak (after removing the linear
# trend, so slow electrode/REF drift alone does not reject a channel) are
# treated as artifact-contaminated for that channel; constant channels are dead.
MAX_PTP_UV = 1500.0
MIN_STD_UV = 0.05


def _orth(m: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the (centred) columns of m."""
    q, _ = np.linalg.qr(m - m.mean(axis=0, keepdims=True))
    return q


class SSVEPClassifier:
    def __init__(self, fs: int, freqs: Sequence[float], harmonics: int = 3,
                 window_s: float = 2.0, fbcca: bool = True, pad_s: float = 0.5,
                 line_hz: float = 60.0):
        self.fs = fs
        self.freqs = [float(f) for f in freqs]
        self.decim = max(1, int(fs // 250))
        self.fs_proc = fs / self.decim
        self.n_win = int(round(window_s * fs))
        self.n_pad = int(round(pad_s * fs))
        self.n_need = self.n_win + self.n_pad          # samples to request from the source
        self.bands = FB_BANDS if fbcca else SINGLE_BAND
        k = np.arange(1, len(self.bands) + 1)
        self.weights = k ** -1.25 + 0.25
        self.notch = iirnotch(line_hz, 30.0, fs)
        self.sos = [butter(4, [lo, hi], btype="band", fs=fs, output="sos") for lo, hi in self.bands]

        t = np.arange(0, self.n_win, self.decim) / fs
        self.refs = []                                 # per frequency: orthonormal reference basis
        for f in self.freqs:
            cols = []
            for h in range(1, harmonics + 1):
                if h * f > self.bands[0][1]:
                    break
                cols += [np.sin(2 * np.pi * h * f * t), np.cos(2 * np.pi * h * f * t)]
            self.refs.append(_orth(np.stack(cols, axis=1)))

    @staticmethod
    def valid_channels(raw: np.ndarray) -> np.ndarray:
        """
        Per-channel usable mask of a (C, N) window in uV (also used by lab_day's
        channel check and the hybrid controller). The linear trend of each channel
        is removed first, so a slow drift across the window (e.g. 2000 uV while the
        reference settles) is not mistaken for an artifact; steps, rail hits and
        large bursts still exceed MAX_PTP_UV, and flat channels fail MIN_STD_UV.
        """
        x = detrend(np.asarray(raw, dtype=np.float64), axis=1, type="linear")
        return (x.std(axis=1) > MIN_STD_UV) & (np.ptp(x, axis=1) < MAX_PTP_UV)

    def scores(self, raw: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        raw: (C, >= n_need) EEG in uV; the newest n_need samples are used.
        Returns (scores per frequency or None if no usable channel, valid-channel mask).
        """
        raw = np.asarray(raw, dtype=np.float64)[:, -self.n_need:]
        valid = self.valid_channels(raw[:, -self.n_win:])
        if not valid.any():
            return None, valid
        x = raw[valid] - raw[valid].mean(axis=1, keepdims=True)
        x = filtfilt(*self.notch, x, axis=1)
        out = np.zeros(len(self.freqs))
        for w, sos in zip(self.weights, self.sos):
            xb = sosfiltfilt(sos, x, axis=1)[:, -self.n_win:][:, ::self.decim]
            qx = _orth(xb.T)
            for i, qy in enumerate(self.refs):
                rho = np.linalg.svd(qx.T @ qy, compute_uv=False)[0]
                out[i] += w * min(rho, 1.0) ** 2
        return out / self.weights.sum(), valid


def baseline_vector(profile: dict, labels: Sequence[str]) -> np.ndarray:
    """Per-label idle baseline from profile["baseline"] (missing / old profile -> 0)."""
    base = profile.get("baseline") or {}
    return np.array([float(base.get(lb, 0.0)) for lb in labels])


class Decider:
    """
    Emits a label when the same target wins `votes` consecutive updates with
    adjusted score >= threshold and a lead of >= margin over the runner-up, where
    adjusted score = raw score - baseline[label] and baseline = the label's mean
    score while the operator looks at the centre (cancels e.g. alpha leaking into
    9 Hz). Default baseline 0 (= plain raw scores).
    """

    def __init__(self, labels: Sequence[str], threshold: float, margin: float, votes: int,
                 baseline: Optional[Sequence[float]] = None):
        self.labels = list(labels)
        self.threshold = threshold
        self.margin = margin
        self.votes = max(1, int(votes))
        self.baseline = np.zeros(len(self.labels)) if baseline is None else np.asarray(baseline, dtype=np.float64)
        self.reset()

    def reset(self):
        self.candidate: Optional[str] = None
        self.count = 0

    def adjust(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores, dtype=np.float64) - self.baseline

    def candidate_of(self, scores: np.ndarray) -> Optional[str]:
        """scores: raw classifier scores (the baseline is subtracted here)."""
        scores = self.adjust(scores)
        order = np.argsort(scores)[::-1]
        best = scores[order[0]]
        second = scores[order[1]] if len(scores) > 1 else 0.0
        if best >= self.threshold and best - second >= self.margin:
            return self.labels[order[0]]
        return None

    def update(self, scores: Optional[np.ndarray]) -> Optional[str]:
        cand = None if scores is None else self.candidate_of(scores)
        if cand is None:
            self.reset()
            return None
        if cand == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = cand, 1
        if self.count >= self.votes:
            self.reset()
            return cand
        return None


def alpha_ratio(raw: np.ndarray, fs: int) -> float:
    """Alpha (8-13 Hz) / broadband (4-30 Hz) power, averaged over channels."""
    x = raw - raw.mean(axis=1, keepdims=True)
    x = x * np.hanning(x.shape[1])
    p = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    a = p[:, (f >= 8) & (f <= 13)].sum(axis=1)
    b = p[:, (f >= 4) & (f <= 30)].sum(axis=1) + 1e-12
    return float(np.mean(a / b))
