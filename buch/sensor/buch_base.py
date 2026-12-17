"""Shared utilities for a sensor-level reproduction of Buch et al. 2021, Cell Reports 35:109193
("Consolidation of human skill linked to waking hippocampo-neocortical replay").

Source reconstruction is deliberately omitted: the decoder operates on the 272 CTF axial
gradiometers rather than on 216 Brainnetome parcels. Everything downstream of the feature
matrix follows the paper's STAR Methods, with ambiguities resolved against the authors'
code at https://github.com/hcps-ninds/Replay (referenced below as [repo]).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator
from scipy.optimize import least_squares
from scipy.signal import resample

# --------------------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------------------
# Located relative to this file; see config.py for the project layout.
BIDS_ROOT = Path(__file__).resolve().parent.parent / "data_Buch"
DERIV_ROOT = Path(__file__).resolve().parent.parent / "results_Buch"
FIG_ROOT = Path(__file__).resolve().parent.parent / "figures_Buch"

SESSION = "meg1"
# README: MEG1 = 6-min rest, 12-min training, 6-min rest -> runs 1, 2, 3 in that order.
RUN_PRE_REST, RUN_TRAINING, RUN_POST_REST = "1", "2", "3"

SFREQ_RAW = 600.0
SFREQ = 200.0          # STAR Methods: source data downsampled 600 -> 200 Hz (5 ms resolution)
L_FREQ, H_FREQ, NOTCH = 1.0, 100.0, 60.0
ICA_N_COMPONENTS = 15  # "pre-whitening with PCA (set to retain the top 15 components)"
RANDOM_STATE = 11901   # [repo] uses this seed throughout

TRAINED_SEQ = (4, 1, 3, 2, 4)
REVERSE_SEQ = (4, 2, 3, 1, 4)
CONTROL_SEQ = (3, 3, 4, 3, 3)
KEYS = (1, 2, 3, 4)
SEQ_LEN = 5
N_ALL_SEQS = len(KEYS) ** SEQ_LEN   # 1024 -- the null set Omega

# Replay durations. STAR Methods: window = 5 * tscl samples at 5 ms -> 25...2500 ms.
TSCL_ALL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 80, 100)
TSCL_FAST = (2, 4, 8, 20)           # 50, 100, 200, 500 ms
# The durations the authors' code actually tests ([repo] seq_control.py dict_compr): 25 ms to 4 s.
TSCL_ORIGINAL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 64, 80, 160)
# Every duration of the STAR Methods and Figure 2B: tscl = 1..100, 25 ms steps to 2,500 ms.
TSCL_DENSE = tuple(range(1, 101))
# [repo] do_replay_rest.py uses the first 20 s of pre-training rest as noise covariance and
# crops it before replay detection.
PRE_REST_CROP_S = 20.0
EARLY_LEARNING_FALLBACK = 11        # paper's group-level cutoff, used if a fit fails

FDR_ALPHA = 0.05
# Epochs are cut wide enough for the largest cross-validated averaging window (dt = 25 samples).
EPOCH_HALF_S = 0.15
# Wider keypress epochs for the time-resolved decoding only (buch_plot_decoding.py), the decoders keep EPOCH_HALF_S.
DECOD_TMIN, DECOD_TMAX = -0.3, 0.4


def subject_ids():
    return sorted(p.name.replace("sub-", "") for p in BIDS_ROOT.glob("sub-*") if p.is_dir())


def meg_path(subject, run, task):
    return (BIDS_ROOT / f"sub-{subject}" / f"ses-{SESSION}" / "meg" /
            f"sub-{subject}_ses-{SESSION}_task-{task}_run-{run}_meg.ds")


def events_path(subject):
    return (BIDS_ROOT / f"sub-{subject}" / f"ses-{SESSION}" / "meg" /
            f"sub-{subject}_ses-{SESSION}_task-training_run-{RUN_TRAINING}_events.tsv")


def deriv_dir(subject, make=True):
    d = DERIV_ROOT / f"sub-{subject}"
    if make:
        d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(subject=None, make=True):
    d = FIG_ROOT if subject is None else FIG_ROOT / f"sub-{subject}"
    if make:
        d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------
# Events and behaviour
# --------------------------------------------------------------------------------------
def load_events(subject):
    """Read the BIDS events.tsv for the training run."""
    df = pd.read_csv(events_path(subject), sep="\t")
    df["trial_number"] = df["trial_number"].astype(int)
    return df


def keypress_table(subject, events=None):
    """KeyDown events only, with numeric key id and onset in seconds."""
    ev = load_events(subject) if events is None else events
    kp = ev[ev["event_type"] == "KeyDown"].copy()
    kp["key"] = kp["keypress_id"].astype(int)
    kp["onset"] = kp["onset"].astype(float)
    return kp.reset_index(drop=True)


def rest_periods(subject, events=None):
    """(start, stop) onsets in seconds of the 36 inter-practice rest periods."""
    ev = load_events(subject) if events is None else events
    starts = ev.loc[ev["event_type"] == "StartRest", ["onset", "trial_number"]]
    stops = ev.loc[ev["event_type"] == "StopRest", ["onset", "trial_number"]]
    out = []
    for (_, a), (_, b) in zip(starts.iterrows(), stops.iterrows()):
        out.append((float(a["onset"]), float(b["onset"]), int(a["trial_number"])))
    return out


def circular_shifts(seq=TRAINED_SEQ):
    """All circular shifts of the target sequence, as tuples."""
    return [tuple(seq[i:] + seq[:i]) for i in range(len(seq))]


def correct_sequence_speed(times_s, keys, target=TRAINED_SEQ, circ_shift=True,
                           dt_ms=1.0, tspan_ms=None):
    """Instantaneous correct sequence speed, ported from [repo] corrSeqSpeed.m (v1.3).

    The STAR Methods description ("inverse of time required to complete a single
    iteration of a correctly generated full 5-item sequence") understates what the
    authors' own code does. corrSeqSpeed.m additionally:
      * replicates each sequence's speed across all 5 of its constituent keypresses;
      * searches every circular shift of the target, then removes the speed bias caused
        by each shift containing a different mix of finger transitions, by zero-meaning
        each shift and re-centring on the mean of the unshifted (41324) row;
      * interpolates onto a dense (1 ms) grid, holding the first and last observed
        values constant beyond the ends.

    Note v1.3 postdates the paper (16 July 2021 vs. publication 8 June 2021), so the
    transition-bias correction may not have been used for the published figures. Set
    circ_shift=False to fall back to the unshifted measure.

    Returns (t_ms, speed) with speed in sequences/second.
    """
    times_ms = np.asarray(times_s, dtype=float) * 1e3
    keys = np.asarray(keys, dtype=int)
    n_kp, n = times_ms.size, len(target)
    if tspan_ms is None:
        tspan_ms = (times_ms[0] if n_kp else 0.0, times_ms[-1] if n_kp else 1.0)
    grid = np.arange(tspan_ms[0], tspan_ms[1] + dt_ms, dt_ms)
    if n_kp < n:
        return grid, np.full(grid.size, np.nan)

    typed = "".join(str(k) for k in keys)
    shifts = circular_shifts(target) if circ_shift else [tuple(target)]
    speed_mat = np.full((len(shifts), n_kp), np.nan)
    for row, shifted in enumerate(shifts):
        pattern = "".join(str(k) for k in shifted)
        for m in re.finditer(pattern, typed):     # non-overlapping, as MATLAB regexp
            i = m.start()
            dt = times_ms[i + n - 1] - times_ms[i]
            if dt > 0:
                speed_mat[row, i:i + n] = 1e3 / dt

    with np.errstate(invalid="ignore"):
        if circ_shift and len(shifts) > 1:
            row_means = np.nanmean(speed_mat, axis=1, keepdims=True)
            speed_mat = speed_mat - row_means + np.nanmean(speed_mat[0])
        mean_speed = np.nanmean(speed_mat, axis=0)

    obs = np.isfinite(mean_speed) & np.isfinite(times_ms)
    if obs.sum() == 0:
        return grid, np.full(grid.size, np.nan)

    x, yv = times_ms[obs], mean_speed[obs]
    x, keep = np.unique(x, return_index=True)      # interpolators reject duplicate x
    yv = yv[keep]
    if x.size >= 3:
        speed = Akima1DInterpolator(x, yv)(grid)   # closest available to MATLAB 'makima'
    else:
        speed = np.interp(grid, x, yv, left=np.nan, right=np.nan)
    speed[grid < x[0]] = yv[0]                     # replicate rather than extrapolate
    speed[grid > x[-1]] = yv[-1]
    return grid, speed


def trial_speed_summary(subject, events=None, n_trials=36, n_grid=60, **kwargs):
    """Per-trial speed summary, computing the speed trace within each practice trial.

    corrSeqSpeed.m is applied per trial, not across the whole run: its own docstring warns
    against "long pauses between sequence repetitions", and interpolating across the 10 s
    rest gaps makes the Akima spline overshoot into negative speeds, which inverts the
    sign of the micro-online/offline gains. Confining each trace to its trial also makes
    micro-offline gain a pure difference across the rest, with nothing interpolated over
    it -- matching the STAR Methods definition.

    Returns (performance, at_start, at_end, traces) where traces is
    (n_trials, n_grid) sampled on a common 0-10 s within-trial grid.
    """
    ev = load_events(subject) if events is None else events
    kp = keypress_table(subject, ev)
    times, keys = kp["onset"].to_numpy(), kp["key"].to_numpy()

    starts = {int(r["trial_number"]): float(r["onset"])
              for _, r in ev[ev["event_type"] == "StartPractice"].iterrows()}
    stops = {int(r["trial_number"]): float(r["onset"])
             for _, r in ev[ev["event_type"] == "StopPractice"].iterrows()}

    perf = np.full(n_trials, np.nan)
    at_start = np.full(n_trials, np.nan)
    at_end = np.full(n_trials, np.nan)
    rel_grid = np.linspace(0.0, 10.0, n_grid)
    traces = np.full((n_trials, n_grid), np.nan)

    for trial in range(1, n_trials + 1):
        if trial not in starts or trial not in stops:
            continue
        t0, t1 = starts[trial], stops[trial]
        sel = (times >= t0) & (times <= t1)
        if sel.sum() < SEQ_LEN:
            continue
        grid, speed = correct_sequence_speed(times[sel], keys[sel],
                                             tspan_ms=(t0 * 1e3, t1 * 1e3), **kwargs)
        if not np.isfinite(speed).any():
            continue
        perf[trial - 1] = np.nanmedian(speed)
        finite = np.flatnonzero(np.isfinite(speed))
        at_start[trial - 1] = speed[finite[0]]
        at_end[trial - 1] = speed[finite[-1]]
        traces[trial - 1] = np.interp((t0 + rel_grid) * 1e3, grid, speed,
                                      left=np.nan, right=np.nan)
    return perf, at_start, at_end, traces


def micro_gains(at_start, at_end):
    """Micro-online and micro-offline gains (STAR Methods).

    micro-online[n]  = speed at end of practice trial n minus speed at its start.
    micro-offline[n] = speed at start of trial n+1 minus speed at end of trial n.
    Their sum telescopes to the total change across early learning.
    """
    online = at_end - at_start
    offline = np.full_like(online, np.nan)
    offline[:-1] = at_start[1:] - at_end[:-1]
    return online, offline


def fit_learning_curve(group_curve):
    """Fit L(t) = C1 + C2 * (1 - exp(-lambda t)); return (params, early-learning cutoff).

    STAR Methods says the cutoff is where the cumulative sum of L reaches 95% of its
    area under the curve. Taken literally that yields T = 35 for any plausible lambda,
    because L is positive and monotonically increasing -- its running sum only reaches
    95% near the final trial. The number the paper reports (T = 11) instead corresponds
    to accumulating the learning *increments*, i.e. the first trial at which
    (L(T) - L(1)) / (L(end) - L(1)) >= 0.95. That reading is used here.
    """
    t = np.arange(1, len(group_curve) + 1, dtype=float)
    ok = np.isfinite(group_curve)
    if ok.sum() < 4:
        return None, EARLY_LEARNING_FALLBACK

    def resid(p):
        c1, c2, lam = p
        return c1 + c2 * (1.0 - np.exp(-lam * t[ok])) - group_curve[ok]

    try:
        fit = least_squares(resid, x0=[float(np.nanmin(group_curve)), 1.0, 0.3],
                            bounds=([0, 0, 0], [5, 15, 2]), method="trf")
    except Exception:
        return None, EARLY_LEARNING_FALLBACK

    c1, c2, lam = fit.x
    curve = c1 + c2 * (1.0 - np.exp(-lam * t))
    span = curve[-1] - curve[0]
    if not np.isfinite(span) or span <= 0:
        return fit.x, EARLY_LEARNING_FALLBACK
    cutoff = int(np.argmax((curve - curve[0]) / span >= 0.95) + 1)
    return fit.x, cutoff


# --------------------------------------------------------------------------------------
# Sequence probability machinery
# --------------------------------------------------------------------------------------
def all_sequences():
    """The 1,024-member set Omega, as an (1024, 5) int array of key ids."""
    grids = np.meshgrid(*([np.array(KEYS)] * SEQ_LEN), indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def sequence_probability(win, seq):
    """p_seq for one sequence given per-position probabilities.

    win : (n, 5, 4) probabilities, last axis ordered as KEYS.
    seq : length-5 tuple of key ids.
    """
    idx = np.array(seq) - 1
    return np.prod(win[:, np.arange(SEQ_LEN), idx], axis=1)


def null_probabilities(win, seqs=None):
    """p_seq for every sequence in Omega. Returns (n, 1024)."""
    seqs = all_sequences() if seqs is None else seqs
    idx = seqs - 1                                   # (1024, 5)
    # (n, 5, 1024) -> product over positions
    gathered = win[:, np.arange(SEQ_LEN)[:, None], idx.T]
    return np.prod(gathered, axis=1)


def detection_threshold(cv_confusion):
    """theta: product over rows of (max off-diagonal count / row sum).

    STAR Methods calls these "maximum off-diagonal detection rates"; [repo] seq_detect.py
    normalises row-wise (i.e. per true key), giving four factors -- one per key, not one
    per sequence position.
    """
    m = np.asarray(cv_confusion, dtype=float)
    factors = []
    for i in range(m.shape[0]):
        off = np.delete(m[i], i)
        row_sum = m[i].sum()
        factors.append(0.0 if row_sum == 0 else off.max() / row_sum)
    return float(np.prod(factors))


def permutation_pvalues(p_target, p_null):
    """p = 1 - percentileofscore(null, target, 'strict') / 100, vectorised.

    The target sequence is itself a member of Omega and 'strict' counts only strictly
    smaller values, so the smallest attainable p-value is 1/1024 = 9.77e-4.
    """
    n_below = (p_null < p_target[:, None]).sum(axis=1)
    return 1.0 - n_below / p_null.shape[1]


def bh_reject(pvals, alpha=FDR_ALPHA):
    """Benjamini-Hochberg step-up. Returns a boolean array aligned with `pvals`."""
    pvals = np.asarray(pvals, dtype=float)
    m = pvals.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pvals, kind="mergesort")
    ranked = pvals[order]
    thresh = np.arange(1, m + 1) / m * alpha
    passing = np.nonzero(ranked <= thresh)[0]
    reject = np.zeros(m, dtype=bool)
    if passing.size:
        reject[order[: passing[-1] + 1]] = True
    return reject


def dedupe_detections(detected, window):
    """Collapse detections falling within one replay-window length to their median index.

    STAR Methods: "each set of multiple detections occurring (within the same tested
    replay duration) was replaced with a single detection at the median time instant".

    This reimplements the "lookback correction" of [repo] seq_control.py. Two deviations,
    both deliberate:
      1. [repo] first runs a string/regex pass whose indices are shifted by one (the
         stringified list carries a leading "["), and which leaves two detections behind
         for short runs. That pass is dropped; the lookback rule below subsumes its intent.
      2. [repo] lets `jj - lookback + 1` go negative near the recording start, which
         silently yields an empty slice, then int(nan) raises and the whole
         subject/duration is dropped by an enclosing try/except. Clamped here instead.
    """
    idx = np.flatnonzero(detected)
    out = np.zeros_like(detected, dtype=bool)
    i = 0
    while i < idx.size:
        start = idx[i]
        j = i
        while j + 1 < idx.size and idx[j + 1] - start < window:
            j += 1
        out[int(np.median(idx[i:j + 1]))] = True
        i = j + 1
    return out


def merge_detections_original(detected, tscl):
    """The authors' duplicate-merging rule, reproduced line by line from [repo] seq_control.py.

    Unlike dedupe_detections (the STAR Methods wording: one detection per replay duration,
    5*tscl samples), the code
      1. collapses each run of consecutive detections. The run is located in the string
         str(list), whose leading "[" shifts every index by one, so for a run a..b the
         first detection a survives, a+1..b are cleared, and for runs of 3 or more a second
         detection is set at (a+b+2)//2 -- two detections per long run;
      2. then merges detections lying within `tscl` samples (its "lookback") into one at
         their median, scanning the original detection indices left to right.
    """
    r = np.asarray(detected).astype(int).copy()
    s = "[" + "".join(str(v) for v in r) + "]"
    for m in re.finditer("1+", s):
        a, b = m.start(), m.end() - 1
        if b - a <= 0:
            continue
        r[a:b] = 0
        c = (a + b) // 2               # Python 2 integer division in the original
        if c - 1 > 0 and r[c - 1] == 0:
            r[c] = 1
    for jj in np.flatnonzero(r > 0):
        lo = max(jj - tscl + 1, 0)     # the original never reaches lo < 0 (see docstring above)
        window = np.flatnonzero(r[lo:jj + 1] > 0)
        if window.size == 0:
            continue
        r[lo:jj + 1] = 0
        r[lo + int(np.median(window))] = 1
    return r.astype(bool)


def replay_rate(n_detections, n_samples, sfreq=SFREQ):
    """Detections per second: counts * fs / T ([repo] Equation 3)."""
    return float(n_detections) * sfreq / float(n_samples)


# --------------------------------------------------------------------------------------
# Sliding-window resampling (STAR Methods Equation 2)
# --------------------------------------------------------------------------------------
def sliding_resampled(X, tscl, valid_starts=None, chunk_bytes=1e7):
    """Yield (indices, resampled) for every window of 5*tscl samples ending at t.

    X : (n_times, n_channels) rest data at SFREQ.
    Each window is compressed to SEQ_LEN time points with scipy.signal.resample, matching
    `resample(Xrest[t - 5*tscl + 1 : t + 1, :], 5)` in the paper.

    valid_starts : optional boolean mask over t marking windows that lie entirely within
    a single rest period (windows must never straddle two concatenated 10 s rests).
    """
    n_times, n_ch = X.shape
    length = SEQ_LEN * tscl
    ends = np.arange(length - 1, n_times)
    if valid_starts is not None:
        ends = ends[valid_starts[ends]]
    if ends.size == 0:
        return

    batch = max(1, int(chunk_bytes / (length * n_ch * 8)))
    for b0 in range(0, ends.size, batch):
        sel = ends[b0:b0 + batch]
        offsets = np.arange(-length + 1, 1)
        win = X[sel[:, None] + offsets[None, :], :]          # (b, length, n_ch)
        if tscl == 1:
            out = win
        else:
            out = resample(win, SEQ_LEN, axis=1)
        yield sel, out


def valid_window_mask(n_times, segment_bounds, tscl):
    """Boolean mask of window end-points whose full window lies inside one segment."""
    length = SEQ_LEN * tscl
    mask = np.zeros(n_times, dtype=bool)
    for start, stop in segment_bounds:
        first_end = start + length - 1
        if first_end < stop:
            mask[first_end:stop] = True
    return mask


# --------------------------------------------------------------------------------------
# Small IO helpers
# --------------------------------------------------------------------------------------
def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable))


def load_json(path):
    return json.loads(Path(path).read_text())


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def correct_sequence_mask(y, trials=None):
    """Indices (sorted, typed order) of keypresses belonging to a full, correctly typed 41324 sequence.

    Not stated in the paper; [repo] kp_decoder.py restricts decoder training to these
    keypresses by regex-matching "41324" over the concatenated key string. With trials (the trial
    number of each keypress), the matching is done within each trial, so that a sequence cannot be
    made of the end of one practice trial and the start of the next.
    """
    y = np.asarray(y)
    trials = np.zeros(len(y), dtype=int) if trials is None else np.asarray(trials)
    target = "".join(str(v) for v in TRAINED_SEQ)
    idx = []
    for trial in np.unique(trials):
        pos = np.flatnonzero(trials == trial)
        s = "".join(str(int(v)) for v in y[pos])
        for m in re.finditer(target, s):
            idx.extend(pos[m.start(): m.start() + SEQ_LEN])
    return np.sort(np.array(idx, dtype=int))
