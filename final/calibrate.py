"""
Offline calibration from a record_session.py file -> operator profile.

  python -m final.calibrate final/recordings/alice_20261208_141500.npz
  python -m final.calibrate rec.npz --subject alice --no-save   # report only

What it does
  1. Channel check (dead / railed / noisy channels), then (--auto-channels, default)
     a search for the best SSVEP channel combination: every 1-4 channel subset of the
     usable EEG channels (no Fp1/Fp2, no Gyro/Acc) is scored with the profile's window,
     and a subset replaces the profile's channels only if it is >= 5 points more
     accurate and its best decision rule is not less safe.
  2. For each window length: classification accuracy (argmax of FBCCA scores)
     over sliding windows inside the STIM periods, plus the confusion matrix.
  3. Idle baseline: each target's mean score over "idle" (look at the centre)
     trials and REST periods. Decisions use score - baseline, which cancels a
     target that scores high for no reason (e.g. 9 Hz next to the 10 Hz alpha).
  4. Picks the shortest window reaching --target-acc, then searches
     (threshold, margin, votes) by replaying the real decision rule over each
     trial: maximise correct detections while keeping wrong commands, false
     triggers during idle and during eyes-closed blocks low.
  5. Eyes closed vs open alpha ratio (backup paradigm).
  6. Saves final/profiles/<subject>.json and a JSON report next to the recording.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import filtfilt, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.config import LABELS, load_profile, save_profile  # noqa: E402
from final.ssvep import Decider, SSVEPClassifier, alpha_ratio  # noqa: E402

ONSET_SKIP_S = 0.3   # ignore the first part of each STIM period (SSVEP build-up)

# Channel search (--auto-channels)
NON_EEG_PREFIXES = ("Gyro", "Acc")      # Cygnus motion channels
EOG_CHANNELS = ("Fp1", "Fp2")           # frontal: dominated by blinks, not SSVEP
MAX_SUBSET = 4                          # largest channel combination tried
MAX_EXHAUSTIVE_POOL = 6                 # <= 6 candidates: all 1..4 subsets (56); more: greedy forward
PREFERRED = ("O1", "O2")                # ties go to combinations containing these
MIN_GAIN = 0.05                         # switch only if >= 5 points more accurate than the profile's


def load_recording(path: Path):
    z = np.load(path, allow_pickle=False)
    rec = {k: z[k] for k in z.files}
    rec["fs"] = int(rec["fs"])
    rec["ch_names"] = [str(c) for c in rec["ch_names"]]
    rec["marker_labels"] = [str(m) for m in rec["marker_labels"]]
    rec["meta"] = json.loads(str(rec["meta"]))
    return rec


def epochs_of(rec):
    """List of (kind, label, start_sample, end_sample) from consecutive markers."""
    idx = np.searchsorted(rec["timestamps"], rec["marker_times"])
    out = []
    for i, m in enumerate(rec["marker_labels"]):
        kind, _, lb = m.partition(":")
        end = idx[i + 1] if i + 1 < len(idx) else rec["data"].shape[1]
        out.append((kind, lb, int(idx[i]), int(min(end, rec["data"].shape[1]))))
    return out


def channel_report(rec):
    rows = []
    for name, x in zip(rec["ch_names"], rec["data"].astype(np.float64)):
        x = x - np.median(x)
        std, ptp = float(np.std(x)), float(np.ptp(x))
        status = "DEAD/RAILED" if std < 0.05 else ("NOISY" if std > 200 else "ok")
        rows.append({"channel": name, "std_uV": round(std, 1), "ptp_uV": round(ptp, 1), "status": status})
    return rows


def _score_span(clf, data, s, e, first_end, step):
    seq = []
    for end in range(first_end, e + 1, step):
        if end - clf.n_need < 0:
            continue
        sc, _ = clf.scores(data[:, end - clf.n_need:end])
        if sc is not None:
            seq.append(sc)
    return np.array(seq)


def no_flicker_spans(eps):
    """REST periods, each merged with the CUE that directly follows it (targets not flickering)."""
    spans = []
    for i, (kind, _, s, e) in enumerate(eps):
        if kind != "rest":
            continue
        if i + 1 < len(eps) and eps[i + 1][0] == "cue":
            e = eps[i + 1][3]
        spans.append((s, e))
    return spans


def score_epochs(rec, eps, ch_idx, labels, freqs, prof, window_s):
    """
    Raw FBCCA scores, sliding every update_s:
      stim   : per STIM epoch (incl. "idle" = look at the centre), (true label, (n, K) scores)
      rest   : windows lying entirely inside REST(+CUE) periods, (n, K) concatenated
      rest_seqs : the same per period                        [baseline + idle false triggers]
      closed : per eyes_closed block, (n, K)                 [false-trigger check]
    """
    fs = rec["fs"]
    clf = SSVEPClassifier(fs, freqs, prof["harmonics"], window_s, prof["fbcca"])
    step = int(prof["update_s"] * fs)
    data = rec["data"][ch_idx].astype(np.float64)
    stim, closed, rest = [], [], []
    for kind, lb, s, e in eps:
        if kind == "stim":
            seq = _score_span(clf, data, s, e, s + int((ONSET_SKIP_S + window_s) * fs), step)
            if len(seq):
                stim.append((lb, seq))
        elif kind == "eyes_closed":
            seq = _score_span(clf, data, s, e, s + clf.n_need, step)
            if len(seq):
                closed.append(seq)
    for s, e in no_flicker_spans(eps):
        seq = _score_span(clf, data, s, e, s + clf.n_need, step)   # whole window (+pad) inside the span
        if len(seq):
            rest.append(seq)
    return {"stim": stim, "closed": closed, "rest_seqs": rest,
            "rest": np.concatenate(rest) if rest else np.zeros((0, len(labels)))}


def idle_baseline(sc):
    """
    Idle baseline from idle-STIM and REST windows: (mean score per label, n_windows);
    zeros if there is no idle data.
    """
    parts = [seq for lb, seq in sc["stim"] if lb == "idle"] + [sc["rest"]]
    parts = [p for p in parts if len(p)]
    if not parts:
        return np.zeros(sc["rest"].shape[1]), 0
    allw = np.concatenate(parts)
    return allw.mean(axis=0), len(allw)


def adjust(scores, base):
    """score - idle baseline, as the online Decider does."""
    return scores - base


def accuracy(scored, labels, base):
    """Argmax accuracy of the adjusted scores over target trials."""
    lab_idx = {lb: i for i, lb in enumerate(labels)}
    conf = np.zeros((len(labels), len(labels)), dtype=int)
    for lb, seq in scored:
        if lb not in lab_idx:
            continue
        for pred in adjust(seq, base).argmax(axis=1):
            conf[lab_idx[lb], pred] += 1
    n = conf.sum()
    return (float(np.trace(conf) / n) if n else 0.0), conf


def dead_updates(prof, labels):
    """
    Updates skipped after a decision online, per label: the step itself, then settle_s
    (driver busy) and refractory_s (counted from the end of the step) run in parallel.
    """
    return {lb: int(np.ceil((prof["step_s"].get(lb, 0.0) + max(prof["settle_s"], prof["refractory_s"]))
                            / prof["update_s"])) for lb in labels}


def _run(seq, d, dead):
    """Decisions over one trial, skipping updates while the car would be busy (as online)."""
    decs, skip_until = [], -1
    for i, sc in enumerate(seq):
        if i < skip_until:
            d.reset()
            continue
        x = d.update(sc)
        if x:
            decs.append((i, x))
            skip_until = i + 1 + dead.get(x, 0)
    return decs


def simulate(scored, labels, thr, margin, votes, update_s, base, closed=(), dead=None, rest=(), guard=1,
             guard_delta=0.0):
    """
    Replay the online rule (on score - idle baseline) over each trial; the Decider
    restarts each trial and is paused for `dead` updates after each decision.
    Idle false triggers are counted over "idle" trials plus `rest` periods; `closed`
    = eyes-closed blocks, counted separately. The *_guard counts use `guard` fewer
    votes and a threshold / margin lowered by `guard_delta` (a safety margin: offline
    idle data is short and its windows overlap, so its rare tail is never seen).
    """
    dead = dead or {}
    correct_first = n_target = wrong = total_dec = 0
    target_time = 0.0
    latencies = []
    cls_ok = {lb: 0 for lb in labels}          # per target: correct decisions, evaluated time
    cls_t = {lb: 0.0 for lb in labels}
    v_guard = max(1, votes - guard)

    def fp(seqs):
        n = sum(len(_run(q, Decider(labels, thr, margin, votes, base), dead)) for q in seqs)
        ng = sum(len(_run(q, Decider(labels, thr - guard_delta, max(0.0, margin - guard_delta), v_guard, base),
                          dead)) for q in seqs)
        return n, ng, sum(len(q) for q in seqs) * update_s

    idle_seqs = [seq for lb, seq in scored if lb == "idle"] + list(rest)
    idle_fp, idle_fp_guard, idle_time = fp(idle_seqs)
    closed_fp, closed_fp_guard, closed_time = fp(closed)
    for lb, seq in scored:
        if lb == "idle":
            continue
        decs = _run(seq, Decider(labels, thr, margin, votes, base), dead)
        dur = len(seq) * update_s
        n_target += 1
        target_time += dur
        total_dec += len(decs)
        wrong += sum(1 for _, x in decs if x != lb)
        if lb in cls_ok:
            cls_ok[lb] += sum(1 for _, x in decs if x == lb)
            cls_t[lb] += dur
        if decs and decs[0][1] == lb:
            correct_first += 1
            latencies.append(decs[0][0] * update_s)
    return {
        "detect_rate": correct_first / n_target if n_target else 0.0,
        "wrong_ratio": wrong / total_dec if total_dec else 0.0,
        "decisions_per_min": 60 * total_dec / target_time if target_time else 0.0,
        "correct_per_min": 60 * (total_dec - wrong) / target_time if target_time else 0.0,
        "correct_per_min_by_class": {lb: 60 * cls_ok[lb] / cls_t[lb] if cls_t[lb] else 0.0 for lb in labels},
        "min_class_per_min": min((60 * cls_ok[lb] / cls_t[lb] for lb in labels if cls_t[lb]), default=0.0),
        "idle_fp_per_min": 60 * idle_fp / idle_time if idle_time else float("nan"),
        "idle_fp": idle_fp,
        "idle_fp_guard": idle_fp_guard,
        "idle_fp_guard_per_min": 60 * idle_fp_guard / idle_time if idle_time else float("nan"),
        "idle_eval_s": idle_time,
        "closed_fp": closed_fp,
        "closed_fp_guard": closed_fp_guard,
        "guard_votes": v_guard,
        "closed_eval_s": closed_time,
        "first_latency_s": float(np.mean(latencies)) if latencies else float("nan"),
    }


def rule_key(r):
    """
    Safety-first ranking of a simulated rule (higher is better), also used across windows:
      1. tier: 2 = error limits met and weakest target fast enough, 1 = limits met only, 0 = neither
      2. fewest false triggers per minute (idle + eyes closed) with the real rule
      3. fewest with the stricter safety-check rule (one vote fewer)
      4. most correct steps/min for the weakest target, then overall
    A wrong step costs more in the race (off track = +1 min) than a slightly slower one.
    """
    t = r["idle_eval_s"] + r["closed_eval_s"]
    fp_rate = 60 * (r["idle_fp"] + r["closed_fp"]) / t if t else 0.0
    guard_rate = 60 * (r["idle_fp_guard"] + r["closed_fp_guard"]) / t if t else 0.0
    return (r["tier"], -round(fp_rate, 2), -round(guard_rate, 2),
            round(r["min_class_per_min"]), round(r["correct_per_min"]))


def search_rule(scored, labels, prof, max_wrong, max_idle_fp, base, closed=(), max_closed_fp=0,
                rest=(), guard=1, guard_sd=0.0, min_votes=3, min_margin=0.02, min_steps=25.0):
    """
    Grid search on the adjusted scores, votes >= min_votes and margin >= min_margin.
    Limits: wrong-command share, and idle / eyes-closed false triggers counted with a
    stricter-than-real rule (`guard` fewer votes, threshold and margin lowered by
    guard_sd x idle std). Ranked by rule_key (safety first); the weakest target must
    reach min_steps correct steps per minute to be in the top tier.
    """
    idle_all = [seq for lb, seq in scored if lb == "idle"] + list(rest)
    if idle_all:
        idle_sd = float(adjust(np.concatenate(idle_all), base).std(axis=0).mean())
    else:   # no idle data: use the spread of the non-best scores during targets
        sc_all = np.sort(np.concatenate([seq for _, seq in scored]), axis=1)
        idle_sd = float(sc_all[:, :-1].std())
    delta = guard_sd * idle_sd
    # A small grid in units of the idle std: a large grid on a few minutes of data picks
    # rules that only fit the noise of this recording (validated on separate mock data).
    thrs = [round(k * idle_sd, 4) for k in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)]
    margins = sorted({round(max(min_margin, m), 4) for m in (0.0, 0.5 * idle_sd, idle_sd)})
    votes_list = [min_votes, min_votes + 1, min_votes + 2]
    has_idle = any(lb == "idle" for lb, _ in scored) or len(rest) > 0
    dead = dead_updates(prof, labels)
    candidates = []
    for thr, mg, v in itertools.product(thrs, margins, votes_list):
        r = simulate(scored, labels, float(thr), mg, v, prof["update_s"], base, closed, dead, rest, guard, delta)
        r["guard_delta"] = delta
        r["idle_sd"] = idle_sd
        safe = (r["wrong_ratio"] <= max_wrong and (not has_idle or r["idle_fp_guard_per_min"] <= max_idle_fp)
                and r["closed_fp_guard"] <= max_closed_fp)
        r["tier"] = (2 if r["min_class_per_min"] >= min_steps - 1e-6 else 1) if safe else 0   # 24.999.. counts as 25
        candidates.append((r["tier"] == 2, r, float(thr), mg, v))
    best = max(candidates, key=lambda c: rule_key(c[1]))
    return best, best[0]


def channel_pool(rec, chans, override=None):
    """
    Candidate SSVEP channels: the recording's channels that are not DEAD/RAILED, minus the
    motion channels (Gyro*/Acc*) and the blink-dominated Fp1/Fp2; `override` = comma list.
    """
    status = {r["channel"]: r["status"] for r in chans}
    if override:
        names = [c.strip() for c in override.split(",") if c.strip()]
        missing = [c for c in names if c not in status]
        if missing:
            print(f"  [WARN] --channel-pool: {missing} not in the recording, ignored")
    else:
        names = [c for c in rec["ch_names"] if not c.startswith(NON_EEG_PREFIXES) and c not in EOG_CHANNELS]
    return [c for c in names if c in status and status[c] != "DEAD/RAILED"]


class PoolFeatures:
    """
    The windows score_epochs() would use, filtered once for every candidate channel, so each
    channel combination only needs the CCA step (filtering and the validity check are per
    channel, hence identical to SSVEPClassifier.scores on the subset). Batched over windows.
    """

    def __init__(self, rec, eps, pool_idx, freqs, prof, window_s):
        fs = rec["fs"]
        self.clf = clf = SSVEPClassifier(fs, freqs, prof["harmonics"], window_s, prof["fbcca"])
        step = int(prof["update_s"] * fs)
        data = rec["data"][pool_idx].astype(np.float64)
        spans = []                                       # (kind, label, window ends), as score_epochs
        for kind, lb, s, e in eps:
            if kind == "stim":
                spans.append(("stim", lb, range(s + int((ONSET_SKIP_S + window_s) * fs), e + 1, step)))
            elif kind == "eyes_closed":
                spans.append(("closed", lb, range(s + clf.n_need, e + 1, step)))
        for s, e in no_flicker_spans(eps):
            spans.append(("rest", "", range(s + clf.n_need, e + 1, step)))
        self.spans, ends = [], []
        for kind, lb, rng in spans:
            r = [end for end in rng if end - clf.n_need >= 0]
            self.spans.append((kind, lb, len(ends), len(ends) + len(r)))
            ends += r
        n_dec = len(range(0, clf.n_win, clf.decim))
        self.valid = np.zeros((len(ends), len(pool_idx)), dtype=bool)
        self.feats = [np.zeros((len(ends), len(pool_idx), n_dec)) for _ in clf.sos]
        for w, end in enumerate(ends):
            raw = data[:, end - clf.n_need:end]
            self.valid[w] = clf.valid_channels(raw[:, -clf.n_win:])
            x = filtfilt(*clf.notch, raw - raw.mean(axis=1, keepdims=True), axis=1)
            for b, sos in enumerate(clf.sos):
                self.feats[b][w] = sosfiltfilt(sos, x, axis=1)[:, -clf.n_win:][:, ::clf.decim]

    def scores(self, sub):
        """(n_windows, K) scores of channel subset `sub` (indices into the pool); NaN = no usable channel."""
        clf, sub = self.clf, np.asarray(sub)
        out = np.full((len(self.valid), len(clf.freqs)), np.nan)
        pats, inv = np.unique(self.valid[:, sub], axis=0, return_inverse=True)
        for p_i, pat in enumerate(pats):
            if not pat.any():
                continue
            rows, chs = np.flatnonzero(inv.ravel() == p_i), sub[pat]
            acc = np.zeros((len(rows), len(clf.freqs)))
            for wt, f in zip(clf.weights, self.feats):
                xb = np.swapaxes(f[rows][:, chs, :], 1, 2)                 # (R, n, k)
                q, _ = np.linalg.qr(xb - xb.mean(axis=1, keepdims=True))
                for i, qy in enumerate(clf.refs):
                    rho = np.linalg.svd(np.swapaxes(q, 1, 2) @ qy, compute_uv=False)[:, 0]
                    acc[:, i] += wt * np.minimum(rho, 1.0) ** 2
            out[rows] = acc / clf.weights.sum()
        return out

    def scored(self, sub, n_labels):
        """score_epochs()-shaped dict for channel subset `sub`."""
        sc_all = self.scores(sub)
        stim, closed, rest = [], [], []
        for kind, lb, a, b in self.spans:
            seq = sc_all[a:b]
            seq = seq[~np.isnan(seq[:, 0])]
            if not len(seq):
                continue
            {"stim": lambda: stim.append((lb, seq)), "closed": lambda: closed.append(seq),
             "rest": lambda: rest.append(seq)}[kind]()
        return {"stim": stim, "closed": closed, "rest_seqs": rest,
                "rest": np.concatenate(rest) if rest else np.zeros((0, n_labels))}


def eval_channels(feats, pool, chs, labels):
    """Argmax accuracy (score - idle baseline) of one channel combination, same scoring as online."""
    sc = feats.scored([pool.index(c) for c in chs], len(labels))
    base, _ = idle_baseline(sc)
    acc, conf = accuracy(sc["stim"], labels, base)
    per_class = {lb: float(row[i] / row.sum()) if row.sum() else 0.0 for i, (lb, row) in enumerate(zip(labels, conf))}
    return {"channels": list(chs), "accuracy": acc, "per_class": per_class, "sc": sc, "base": base}


def subset_rank(e):
    """Higher accuracy first (to 0.1 point), then fewer channels, then containing O1/O2."""
    return (round(e["accuracy"], 3), -len(e["channels"]), any(c in PREFERRED for c in e["channels"]))


def search_channels(rec, eps, pool, original, labels, freqs, prof, args, top_n=5):
    """
    Score channel combinations of `pool` with the profile's window / filter bank; the top_n
    by accuracy (and the profile's own channels) then get a full decision-rule search.
    A combination replaces `original` only if it is >= MIN_GAIN more accurate AND its best rule
    ranks no lower by rule_key (no less safe) - accuracy on a few minutes of data alone overfits.
    Returns (chosen channels, report dict).
    """
    window_s = float(prof["window_s"])
    cache = {}
    feat_pool = pool + [c for c in (original or []) if c not in pool]      # the profile's channels too
    feats = PoolFeatures(rec, eps, [rec["ch_names"].index(c) for c in feat_pool], freqs, prof, window_s)

    def ev(chs, store=True):
        key = tuple(sorted(chs, key=feat_pool.index))
        if key in cache:
            return cache[key]
        e = eval_channels(feats, feat_pool, key, labels)
        if store:                               # the ranking holds only combinations of the pool
            cache[key] = e
        return e

    if len(pool) <= MAX_EXHAUSTIVE_POOL:
        method = "exhaustive"
        for k in range(1, min(MAX_SUBSET, len(pool)) + 1):
            for chs in itertools.combinations(pool, k):
                ev(chs)
    else:                                   # greedy forward selection
        method = "greedy"
        chosen = []
        while len(chosen) < MAX_SUBSET:
            best = max((ev(chosen + [c]) for c in pool if c not in chosen), key=subset_rank)
            if chosen and subset_rank(best) <= subset_rank(ev(chosen)):
                break
            chosen = best["channels"]
    ranked = sorted(cache.values(), key=subset_rank, reverse=True)
    orig = ev(original, store=all(c in pool for c in original)) if original else None

    def rule_of(e):
        if "rule" not in e:
            (_, r, thr, mg, v), _ = search_rule(
                e["sc"]["stim"], labels, prof, args.max_wrong, args.max_idle_fp, e["base"], e["sc"]["closed"],
                args.max_closed_fp, e["sc"]["rest_seqs"], args.guard_votes, args.guard_sd, args.min_votes,
                args.min_margin, args.min_steps)
            e["rule"], e["rule_params"] = r, (thr, mg, v)
        return e["rule"]

    top = ranked[:top_n]
    for e in top + ([orig] if orig else []):
        rule_of(e)
    chosen, reason = (orig["channels"] if orig else top[0]["channels"]), "kept the profile's channels"
    if not orig:
        reason = "the profile's channels are unusable: best combination"
    else:
        for e in top:
            # The rule must also drive every target: at chance level many combinations look a few
            # points better by luck, and with zero steps "no less safe" would be trivially true.
            if (e["accuracy"] >= orig["accuracy"] + MIN_GAIN - 1e-9 and rule_key(e["rule"]) >= rule_key(orig["rule"])
                    and e["rule"]["min_class_per_min"] > 0):
                chosen = e["channels"]
                reason = (f"+{(e['accuracy'] - orig['accuracy']) * 100:.1f} points over the profile's channels, "
                          f"rule no less safe")
                break
        else:
            if top and top[0]["accuracy"] >= orig["accuracy"] + MIN_GAIN - 1e-9:
                reason = ("kept the profile's channels: the more accurate combinations had a less safe rule "
                          "or one that drives no step for some target (likely chance-level differences)")
    if not orig and not top:
        raise SystemExit("No usable channel combination.")

    def row(e):
        r = e.get("rule")
        return {"channels": e["channels"], "accuracy": round(e["accuracy"], 4),
                "per_class": {k: round(v, 4) for k, v in e["per_class"].items()},
                "rule_tier": r["tier"] if r else None,
                "rule_correct_per_min": round(r["correct_per_min"], 1) if r else None,
                "rule_min_class_per_min": round(r["min_class_per_min"], 1) if r else None}

    report = {"method": method, "pool": pool, "window_s": window_s, "fbcca": bool(prof["fbcca"]),
              "n_evaluated": len(cache), "original": row(orig) if orig else None,
              "top": [row(e) for e in top], "chosen": chosen, "reason": reason}
    return chosen, report


def cfg_name(cfg):
    w, fb = cfg
    return f"window {w:3.1f}s {'FBCCA' if fb else 'CCA  '}"


def main():
    p = argparse.ArgumentParser(description="Calibrate SSVEP decision rule from a recording")
    p.add_argument("recording")
    p.add_argument("--subject", default=None, help="Profile name to save (default: from the recording)")
    p.add_argument("--profile", default=None, help="Base profile (default: subject's / recording's)")
    p.add_argument("--windows", default="1,1.5,2,2.5,3,4", help="Window lengths (s) to evaluate")
    p.add_argument("--target-acc", type=float, default=0.90)
    p.add_argument("--max-wrong", type=float, default=0.05, help="Max share of wrong commands")
    p.add_argument("--max-idle-fp", type=float, default=1.0, help="Max false triggers per minute while idle")
    p.add_argument("--max-closed-fp", type=int, default=0,
                   help="Max false triggers over all eyes-closed blocks (default 0)")
    p.add_argument("--guard-votes", type=int, default=1,
                   help="Idle / eyes-closed limits are checked with this many fewer votes (default 1)")
    p.add_argument("--guard-sd", type=float, default=0.0,
                   help="... and with threshold/margin lowered by this many idle stds (default 0)")
    p.add_argument("--fbcca", choices=("both", "on", "off"), default="both",
                   help="Try filter-bank CCA, plain CCA, or both (default) and keep the better")
    p.add_argument("--min-eval-s", type=float, default=2.0,
                   help="Only search windows leaving this much of each STIM trial to evaluate (default 2)")
    p.add_argument("--min-votes", type=int, default=3,
                   help="Consecutive votes needed: search only >= this (default 3)")
    p.add_argument("--min-margin", type=float, default=0.02,
                   help="Lead over the runner-up: search only >= this (default 0.02)")
    p.add_argument("--min-steps", type=float, default=25.0,
                   help="Correct steps/min the weakest target should reach (default 25: >= 3 steps in a 10 s gaze after the window fills)")
    p.add_argument("--auto-channels", action=argparse.BooleanOptionalAction, default=True,
                   help="Search the best 1-4 channel combination (default on; --no-auto-channels keeps the "
                        "profile's channels)")
    p.add_argument("--channel-pool", default=None,
                   help="Candidate channels for --auto-channels, e.g. O1,O2,Pz,Fz (default: all usable EEG "
                        "channels except Fp1/Fp2)")
    p.add_argument("--no-save", action="store_true", help="Print only; write no report and no profile")
    args = p.parse_args()
    t_start = time.perf_counter()

    path = Path(args.recording)
    rec = load_recording(path)
    meta = rec["meta"]
    subject = args.subject or meta.get("subject", "operator")
    prof = load_profile(args.profile or (subject if (Path(__file__).parent / "profiles" / f"{subject}.json").exists()
                                         else meta.get("profile", "default")))
    prof["freqs"] = {k: float(v) for k, v in meta["freqs"].items()}
    labels = [lb for lb in LABELS if lb in prof["freqs"]]
    freqs = [prof["freqs"][lb] for lb in labels]
    fs = rec["fs"]
    print(f"\n=== {path.name}: {rec['data'].shape[1] / fs:.0f}s @ {fs} Hz, subject '{subject}', "
          f"targets {dict(zip(labels, freqs))} ===")

    # 1. channels
    print("\n[1] Channel quality")
    chans = channel_report(rec)
    for r in chans:
        print(f"  {r['channel']:>4}: std {r['std_uV']:9.1f} uV  ptp {r['ptp_uV']:10.1f} uV  {r['status']}")
    usable = [c for c in prof["channels"] if c in rec["ch_names"] and
              next(r for r in chans if r["channel"] == c)["status"] != "DEAD/RAILED"]
    if not usable and not args.auto_channels:
        raise SystemExit(f"None of the SSVEP channels {prof['channels']} is usable - check the headset.")
    if usable != prof["channels"]:
        print(f"  -> using {usable} instead of {prof['channels']}")
        prof["channels"] = usable

    eps = epochs_of(rec)
    stim_s = meta.get("stim_s", 5.0)

    channel_search = None
    if args.auto_channels:
        pool = channel_pool(rec, chans, args.channel_pool)
        # the profile's window if it fits the STIM trials, else the longest that does
        w_sel = min(float(prof["window_s"]), stim_s - ONSET_SKIP_S - 0.5)
        print(f"\n[1b] Channel search: {len(pool)} candidates {pool}, window {w_sel:g}s "
              f"{'FBCCA' if prof['fbcca'] else 'CCA'} (the profile's), argmax accuracy of score - idle baseline")
        if not pool:
            if not usable:
                raise SystemExit("No usable EEG channel - check the headset.")
            print("  (no candidates - keeping the profile's channels)")
        else:
            t0 = time.perf_counter()
            chosen, channel_search = search_channels(rec, eps, pool, usable, labels, freqs,
                                                     {**prof, "window_s": w_sel}, args)
            channel_search["elapsed_s"] = round(time.perf_counter() - t0, 1)
            print(f"  {channel_search['n_evaluated']} combinations ({channel_search['method']}) "
                  f"in {channel_search['elapsed_s']:.0f}s. Top {len(channel_search['top'])}"
                  + " (rule = best decision rule found: tier 2 ok / 1 slow / 0 limits not met, correct steps/min):")
            print(f"  {'#':>2}  {'channels':<18} {'acc':>6}  " + "  ".join(f"{lb:>7}" for lb in labels)
                  + "   rule")
            rows = [(str(i + 1), r) for i, r in enumerate(channel_search["top"])]
            if channel_search["original"]:
                rows.append(("now", channel_search["original"]))
            for tag, r in rows:
                print(f"  {tag:>3} {','.join(r['channels']):<18} {r['accuracy'] * 100:5.1f}%  "
                      + "  ".join(f"{r['per_class'][lb] * 100:6.0f}%" for lb in labels)
                      + f"   tier {r['rule_tier']} {r['rule_correct_per_min']:5.1f}/min")
            print(f"  -> {chosen}: {channel_search['reason']}")
            prof["channels"] = chosen
            usable = chosen
    ch_idx = [rec["ch_names"].index(c) for c in usable]

    # 2. window length
    idle_trials = [(s, e) for kind, lb, s, e in eps if kind == "stim" and lb == "idle"]
    idle_rec_s = sum(e - s for s, e in idle_trials) / fs
    print(f"\n  Idle (look at the centre) data: {len(idle_trials)} trials, {idle_rec_s:.0f} s recorded"
          + ("  [few idle trials: false-trigger estimate is rough - record with --idle-per-block 2+]"
             if idle_rec_s < 40 else ""))

    print("\n[2] Accuracy (argmax of score - idle baseline) vs window length and filter bank")
    # Configurations = (window length, filter bank on/off). Filter-bank CCA favours targets whose
    # harmonics fall in the higher sub-bands (12/15 Hz) over low ones (9 Hz), so both are tried.
    fb_opts = {"both": [True, False], "on": [True], "off": [False]}[args.fbcca]
    per_window = {}
    for fb, wlen in itertools.product(fb_opts, [float(x) for x in args.windows.split(",")]):
        if wlen + ONSET_SKIP_S > stim_s:
            continue
        sc = score_epochs(rec, eps, ch_idx, labels, freqs, {**prof, "fbcca": fb}, wlen)
        base_w, n_base = idle_baseline(sc)
        acc, conf = accuracy(sc["stim"], labels, base_w)
        per_window[(wlen, fb)] = (sc, acc, conf, base_w)
        print(f"  {cfg_name((wlen, fb))}: accuracy {acc * 100:5.1f}%   idle baseline "
              + " ".join(f"{lb} {m:.3f}" for lb, m in zip(labels, base_w))
              + f"  ({n_base} windows)")
    if not any(sc["stim"] for sc, *_ in per_window.values()):   # also true if per_window is empty
        raise SystemExit("No STIM epochs found in the recording.")

    # Window choice: run the decision-rule search for every window that reaches --target-acc
    # and keep the one whose best rule works best online (argmax accuracy alone ignores
    # false triggers and how many steps the rule actually produces).
    # Long windows leave little of each trial to evaluate (stim_s - onset - window), which makes
    # the false-trigger estimate meaningless, so they are only searched if nothing else qualifies.
    good = [w for w, (_, a, _, _) in per_window.items() if a >= args.target_acc]
    evaluable = [w for w in good if stim_s - ONSET_SKIP_S - w[0] >= args.min_eval_s] or good
    print(f"\n  Rule search per window (accuracy >= {args.target_acc * 100:.0f}%, "
          f">= {args.min_eval_s:g}s of each trial left to evaluate):")
    rules = {}
    for w in (evaluable or list(per_window)):
        sc_w, _, _, base_w = per_window[w]
        rules[w] = search_rule(sc_w["stim"], labels, prof, args.max_wrong, args.max_idle_fp,
                               base_w, sc_w["closed"], args.max_closed_fp, sc_w["rest_seqs"], args.guard_votes,
                               args.guard_sd, args.min_votes, args.min_margin, args.min_steps)
        (_, r, t_, m_, v_), f_ = rules[w]
        print(f"  {cfg_name(w)}: thr {t_:.4f} margin {m_:.3f} votes {v_}  detect {r['detect_rate'] * 100:3.0f}%  "
              f"{r['correct_per_min']:5.1f} correct steps/min (weakest {r['min_class_per_min']:4.1f})  wrong {r['wrong_ratio'] * 100:4.1f}%  "
              f"idle fp {r['idle_fp']}/{r['idle_fp_guard']} in {r['idle_eval_s']:.0f}s  "
              f"closed fp {r['closed_fp']}/{r['closed_fp_guard']}"
              + {2: "", 1: "  [weakest target too slow]", 0: "  [error limits not met]"}[r["tier"]])
    # same safety-first ranking across windows; ties -> shorter window (less carry-over after
    # the operator changes target)
    wsel = max(rules, key=lambda w: (rule_key(rules[w][0][1]), -w[0]))
    sc, acc, conf, base = per_window[wsel]
    scored = sc["stim"]
    print(f"  -> {cfg_name(wsel)} ({acc * 100:.1f}%)" + ("" if good else
          f"  [below target {args.target_acc * 100:.0f}% - consider other frequencies / check electrodes]"))
    print("\n  Confusion matrix (rows = true, cols = predicted):")
    print("           " + "".join(f"{lb:>9}" for lb in labels))
    for lb, row in zip(labels, conf):
        print(f"  {lb:>8} " + "".join(f"{n:9d}" for n in row))
    per_class = {lb: float(row[i] / row.sum()) if row.sum() else 0.0 for i, (lb, row) in enumerate(zip(labels, conf))}
    best_cls = max(per_class, key=per_class.get)
    print("  Per-target accuracy: " + ", ".join(f"{lb} {v * 100:.0f}%" for lb, v in per_class.items()))
    if best_cls != "forward":
        print(f"  Hint: '{best_cls}' ({prof['freqs'][best_cls]:g} Hz) is the most reliable target; FORWARD is used "
              f"most, consider swapping their frequencies in the profile.")

    # 3. decision rule
    print("\n[3] Decision rule search (replaying the online rule per trial, on score - idle baseline)")
    (ok, res, thr, mg, v), feasible = rules[wsel] if wsel in rules else \
        search_rule(scored, labels, prof, args.max_wrong, args.max_idle_fp, base, sc["closed"], args.max_closed_fp,
                    sc["rest_seqs"], args.guard_votes, args.guard_sd, args.min_votes, args.min_margin,
                    args.min_steps)
    print(f"  threshold {thr:.4f}  margin {mg:.3f}  votes {v}  (on adjusted score)")
    print(f"  detected {res['detect_rate'] * 100:.0f}% of trials, first command after {res['first_latency_s']:.2f}s, "
          f"wrong commands {res['wrong_ratio'] * 100:.1f}%, {res['correct_per_min']:.1f} correct steps/min")
    print("  correct steps/min per target: " + ", ".join(
        f"{lb} {v:.1f}" for lb, v in res["correct_per_min_by_class"].items()))
    print(f"  idle false triggers {res['idle_fp']} in {res['idle_eval_s']:.0f} s evaluated "
          f"(idle trials: {idle_rec_s:.0f} s recorded, + rest periods) = {res['idle_fp_per_min']:.2f}/min; "
          f"eyes closed {res['closed_fp']} in {res['closed_eval_s']:.0f} s")
    print(f"  safety check ({res['guard_votes']} votes, threshold/margin -{res['guard_delta']:.4f}): "
          f"idle {res['idle_fp_guard']}, "
          f"eyes closed {res['closed_fp_guard']} false triggers")
    if res["tier"] == 0:
        print("  [WARN] No setting met the error limits - picked the safest one. Record again or change frequencies.")
    elif res["tier"] == 1:
        print(f"  [WARN] No safe setting reached {args.min_steps:g} steps/min for every target - picked the safest; "
              f"the weakest target will be slow.")

    # 4. alpha
    print("\n[4] Eyes closed vs open (alpha ratio on O1/O2)")
    occ = [rec["ch_names"].index(c) for c in ("O1", "O2") if c in rec["ch_names"]]
    alpha = {"eyes_closed": [], "eyes_open": []}
    data = rec["data"][occ].astype(np.float64)
    for kind, _, s, e in eps:
        if kind in alpha:
            for a in range(s + fs, e - 2 * fs + 1, fs // 2):
                alpha[kind].append(alpha_ratio(data[:, a:a + 2 * fs], fs))
    alpha_res = {}
    if alpha["eyes_closed"] and alpha["eyes_open"]:
        c, o = np.array(alpha["eyes_closed"]), np.array(alpha["eyes_open"])
        cut = (np.median(c) + np.median(o)) / 2
        sep = ((c > cut).sum() + (o <= cut).sum()) / (len(c) + len(o))
        alpha_res = {"closed_median": float(np.median(c)), "open_median": float(np.median(o)),
                     "threshold": float(cut), "separation": float(sep)}
        print(f"  closed {np.median(c):.2f} vs open {np.median(o):.2f}  -> threshold {cut:.2f}, "
              f"separable {sep * 100:.0f}% of 2s windows")
    else:
        print("  (no eyes blocks in this recording)")

    # 5. save
    baseline = {lb: round(float(b), 4) for lb, b in zip(labels, base)}
    prof.pop("baseline_scale", None)
    prof.update({"name": subject, "window_s": wsel[0], "fbcca": wsel[1], "baseline": baseline,
                 "score_threshold": round(thr, 4), "margin": mg, "votes": v})
    if alpha_res:
        prof["alpha_threshold"] = round(alpha_res["threshold"], 4)
    report = {"recording": path.name, "subject": subject, "channels": chans,
              "ssvep_channels": prof["channels"], "channel_search": channel_search,
              "elapsed_s": round(time.perf_counter() - t_start, 1),
              "accuracy_by_window": {cfg_name(w): a for w, (_, a, _, _) in per_window.items()},
              "window_s": wsel[0], "fbcca": wsel[1], "baseline": baseline,
              "accuracy": acc, "target_acc": args.target_acc, "min_steps": args.min_steps,
              "idle_trials": len(idle_trials),
              "idle_recorded_s": idle_rec_s,
              "confusion": conf.tolist(), "labels": labels, "per_class": per_class,
              "rule": {"threshold": thr, "margin": mg, "votes": v, **res, "met_limits": feasible},
              "alpha": alpha_res}
    print(f"\n  SSVEP channels: {prof['channels']}   (calibration took {report['elapsed_s']:.0f}s)")
    if args.no_save:
        print("\n[INFO] --no-save: no report or profile written.")
        return
    rep_path = path.with_name(path.stem + "_calib.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Report: {rep_path}")
    print(f"[OK] Profile saved: {save_profile(prof, subject)}")
    print(f"     Drive: python -m final.ssvep_car --profile {subject}")


if __name__ == "__main__":
    main()
