""" Paths and constants, MEG reading and cleaning, keypress decoders, replay detection and
plotting.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import mne
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from scipy.interpolate import PchipInterpolator
from scipy.signal import resample
from scipy.stats import ttest_rel
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     permutation_test_score)
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

mne.set_log_level("error")
warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------------------
# BUCH_BIDS: the BIDS dataset; BUCH_SUBJECTS_DIR: the FastSurfer/FreeSurfer anatomy made by the anatomy stage of
# source_level_buch.py (BUCH_BIDS/derivatives/freesurfer by default); BUCH_DERIV: the results and figures go to
# BUCH_DERIV/source (BUCH_BIDS/derivatives by default, as for buch/sensor)
BIDS = Path(os.environ.get("BUCH_BIDS", "/path/to/buch_dataset"))                 # OpenNeuro ds006502
SUBJECTS_DIR = Path(os.environ.get("BUCH_SUBJECTS_DIR", BIDS / "derivatives" / "freesurfer"))
RESULTS = Path(os.environ.get("BUCH_DERIV", BIDS / "derivatives")) / "source" / "results"
FIGURES = RESULTS.parent / "figures"

SESSION = "meg1"
RUNS = {"pre": ("1", "rest"), "training": ("2", "training"), "post": ("3", "rest")}
SFREQ_RAW, SFREQ = 600.0, 200.0
L_FREQ, H_FREQ, NOTCH = 1.0, 100.0, 60.0
ICA_N_COMPONENTS = 15
GAZE_CHANNELS = ("UADC009", "UADC010")      # eye-tracker gaze, used as EOG proxies
SEED = 11901                                # [code] seed

KEYS = (1, 2, 3, 4)
SEQ_LEN = 5
TARGETS = {"forward": (4, 1, 3, 2, 4), "reverse": (4, 2, 3, 1, 4), "control": (3, 3, 4, 3, 3)}
# Replay durations. At 200 Hz, 1 sample = 5 ms. A TSCLS of 1 means time-laggeg replay at 5ms here.
TSCLS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 80, 100)
PRE_CROP_S = 20.0           # first 20 s of pre-training rest is used as noise covariance
EPOCH_HALF_S = 0.15         # keypress epochs +/- 150 ms
FDR_ALPHA = 0.05
N_PERM = 100                # label permutations per decoder criterion (1000 in the original code)


def subject_ids():
    return sorted(p.name[4:] for p in BIDS.glob("sub-*") if p.is_dir())


def out_dir(subject, variant):
    d = RESULTS / variant / f"sub-{subject}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fig_dir(variant):
    d = FIGURES / variant
    d.mkdir(parents=True, exist_ok=True)
    return d


def meg_path(subject, label):
    run, task = RUNS[label]
    return (BIDS / f"sub-{subject}" / f"ses-{SESSION}" / "meg" /
            f"sub-{subject}_ses-{SESSION}_task-{task}_run-{run}_meg.ds")


def load_events(subject):
    f = (BIDS / f"sub-{subject}" / f"ses-{SESSION}" / "meg" /
         f"sub-{subject}_ses-{SESSION}_task-training_run-2_events.tsv")
    ev = pd.read_csv(f, sep="\t")
    ev["trial_number"] = ev["trial_number"].astype(int)
    return ev


def trial_times(ev, start, stop):
    """{trial: (start, stop)} onsets in seconds of two event types."""
    a = dict(ev.loc[ev.event_type == start, ["trial_number", "onset"]].values)
    b = dict(ev.loc[ev.event_type == stop, ["trial_number", "onset"]].values)
    return {int(t): (a[t], b[t]) for t in sorted(a) if t in b}


def keypresses(subject, duration_s):
    """Keypresses used for decoder training: onset, key, trial.

    Keypresses within EPOCH_HALF_S of the recording edges are left out, and pairs of
    keypresses on the same 200-Hz sample are dropped.
    """
    ev = load_events(subject)
    kp = ev[ev.event_type == "KeyDown"]
    onset, key, trial = (kp.onset.to_numpy(float), kp.keypress_id.to_numpy(int),
                         kp.trial_number.to_numpy(int))
    keep = (onset > EPOCH_HALF_S) & (onset < duration_s - EPOCH_HALF_S)
    onset, key, trial = onset[keep], key[keep], trial[keep]
    samp = np.round(onset * SFREQ).astype(int)
    dup = np.flatnonzero(np.diff(samp) == 0)
    keep = np.ones(len(onset), bool)
    keep[np.r_[dup, dup + 1]] = False
    return onset[keep], key[keep], trial[keep]


def correct_sequence_mask(y):
    """Indices of keypresses inside a fully correct 41324."""
    s = "".join(map(str, y))
    return np.array([i for m in re.finditer("41324", s)
                     for i in range(m.start(), m.start() + SEQ_LEN)], int)


# --------------------------------------------------------------------------------------
# MEG reading and cleaning
# --------------------------------------------------------------------------------------
def read_raw(subject, label, preload=True):
    """Read a CTF run; most .ds files need the EEG-position step of the reader skipped."""
    path = meg_path(subject, label)
    try:
        raw = mne.io.read_raw_ctf(path, preload=preload)
    except RuntimeError as err:
        if "EEG position" not in str(err):
            raise
        import mne.io.ctf.info as ctf_info
        original, ctf_info._add_eeg_pos = ctf_info._add_eeg_pos, lambda *a: None
        try:
            raw = mne.io.read_raw_ctf(path, preload=preload)
        finally:
            ctf_info._add_eeg_pos = original
    return raw.pick(["meg", "ref_meg", "stim", "misc"])


def filter_raw(raw):
    picks = mne.pick_types(raw.info, meg=True, ref_meg=True)
    raw.notch_filter(NOTCH, picks=picks)
    raw.filter(L_FREQ, H_FREQ, picks=picks, fir_design="firwin")
    gaze = {ch: "eog" for ch in raw.ch_names if ch.startswith(GAZE_CHANNELS)}
    raw.set_channel_types(gaze)
    return raw


def ica_paths(subject, label):
    d = RESULTS / "ica" / f"sub-{subject}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"sub-{subject}_{label}_ica.fif", d / f"sub-{subject}_{label}_exclude.json"


def clean_raw(subject, label):
    """Filtered (1-100 Hz, 60 Hz notch), ICA-cleaned run at 600 Hz.
    ICA: FastICA on 15 PCA components of the MEG channels; components correlating with
    a synthetic ECG or with the eye-tracker gaze are removed automatically. The fit is saved and reused.
    """
    raw = filter_raw(read_raw(subject, label))
    f_ica, f_exc = ica_paths(subject, label)
    if f_ica.exists():
        ica = mne.preprocessing.read_ica(f_ica)
        ica.exclude = json.loads(f_exc.read_text())
    else:
        ica = mne.preprocessing.ICA(n_components=ICA_N_COMPONENTS, method="fastica",
                                    max_iter=1000, random_state=SEED)
        ica.fit(raw, picks=mne.pick_types(raw.info, meg=True, ref_meg=False))
        exclude = set()
        try:
            exclude |= set(ica.find_bads_ecg(raw, method="correlation", threshold="auto")[0])
        except Exception:
            pass
        eog = [ch for ch in raw.ch_names if ch.startswith(GAZE_CHANNELS)]
        if eog:
            try:
                exclude |= set(ica.find_bads_eog(raw, ch_name=eog)[0])
            except Exception:
                pass
        ica.exclude = sorted(int(i) for i in exclude)
        ica.save(f_ica, overwrite=True)
        f_exc.write_text(json.dumps(ica.exclude))
    ica.apply(raw)
    return raw


# --------------------------------------------------------------------------------------
# Keypress decoders
# --------------------------------------------------------------------------------------
class SourceCombiner(BaseEstimator, TransformerMixin):
    """Mean over +/- win samples around the epoch centre (the keypress)."""

    def __init__(self, win=5):
        self.win = win

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        c = X.shape[2] // 2
        return X[:, :, c - self.win: c + self.win + 1].mean(2)


def _pred(est, X):
    return np.asarray(est.classes_)[est.predict_proba(X).argmax(1)]


def _recalls(est, X, y):
    p = _pred(est, X)
    return np.array([np.mean(p[y == k] == k) for k in KEYS])


CRITERIA = {
    "F1": lambda est, X, y: f1_score(y, _pred(est, X), average="macro"),
    "BA": lambda est, X, y: float(_recalls(est, X, y).mean()),
    "WBA": lambda est, X, y: float(np.array([2, 2, 2, 1]) / 7 @ _recalls(est, X, y)),
}


def pipeline():
    return Pipeline([("feature", SourceCombiner()),
                     ("sampler", RandomOverSampler(random_state=SEED)),
                     ("scaler", RobustScaler()),
                     ("svc", SVC(kernel="rbf", shrinking=False, probability=True,
                                 random_state=SEED))])


def grid(n):
    """Hyper-parameter grid for the decoder's GridSearchCV."""
    return {"feature__win": [5, 10, 25], "scaler__with_centering": [True, False],
            "scaler__with_scaling": [True, False], "svc__C": [0.1, 0.5, 1, 10, 50, 100, 1000],
            "svc__gamma": [1.0 / (2 * n)]}


def rest_proba(est, X):
    """Probabilities of single time points during rest"""
    p = est.named_steps["svc"].predict_proba(est.named_steps["scaler"].transform(X))
    return p[:, [list(est.named_steps["svc"].classes_).index(k) for k in KEYS]]


def cv_proba(params, X, y):
    """5-fold cross-validated probabilities"""
    order = np.random.RandomState(SEED).permutation(len(y))
    p = cross_val_predict(pipeline().set_params(**params), X[order], y[order],
                          cv=StratifiedKFold(5), method="predict_proba")
    out = np.empty_like(p)
    out[order] = p
    return out


def train_decoder(X, y, params=None, shuffle_seed=None):
    """Grid search per criterion, permutation test, selection on practice detection.

    X: (n_keypresses, n_features, n_times) epochs of the correct-sequence keypresses.
    With `params`, no search: a decoder with these hyper-parameters is fitted (and with
    `shuffle_seed`, on labels permuted once: the shuffled-label control). theta always
    comes from the decoder's own cross-validated confusion matrix.
    Returns a dict, or None if no criterion beats its permutation null.
    """
    order = np.random.RandomState(SEED).permutation(len(y))
    if shuffle_seed is not None:
        y = np.random.RandomState(shuffle_seed).permutation(y)
    if params is not None:
        cands = {"fixed": params}
    else:
        cands = {}
        splits = list(StratifiedKFold(5).split(X[order], y[order]))
        for name, scorer in CRITERIA.items():
            search = GridSearchCV(pipeline(), grid(len(y)), cv=splits, scoring=scorer).fit(
                X[order], y[order])
            _, _, p = permutation_test_score(search.best_estimator_, X[order], y[order],
                                             cv=splits, scoring=scorer, n_permutations=N_PERM,
                                             random_state=SEED)
            if p < 0.05:
                cands[name] = search.best_params_
        if not cands:
            return None
    best = None
    for name, params in cands.items():
        proba = cv_proba(params, X, y)
        win = proba.reshape(-1, SEQ_LEN, len(KEYS))
        null = null_probabilities(win)
        rate = float(np.mean(permutation_pvalues(null[:, FWD], null) < 0.05))
        if best is None or rate > best["detection_rate"]:
            cm = confusion_matrix(y, np.array(KEYS)[proba.argmax(1)], labels=list(KEYS))
            best = dict(name=name, params=params, cv_confusion=cm, detection_rate=rate)
    best["theta"] = detection_threshold(best["cv_confusion"])
    best["estimator"] = pipeline().set_params(**best["params"]).fit(X[order], y[order])
    return best


# --------------------------------------------------------------------------------------
# Replay detection
# --------------------------------------------------------------------------------------
ALL_SEQS = np.stack([g.ravel() for g in np.meshgrid(*[np.array(KEYS)] * SEQ_LEN,
                                                     indexing="ij")], 1)      # (1024, 5)


def seq_index(seq):
    return int(np.flatnonzero((ALL_SEQS == np.array(seq)).all(1))[0])


FWD = seq_index(TARGETS["forward"])
TARGET_IDX = [seq_index(s) for s in TARGETS.values()]


def null_probabilities(win):
    """Product of the 5 position probabilities for all 1,024 sequences: (n, 1024)."""
    return np.prod(win[:, np.arange(SEQ_LEN)[:, None], (ALL_SEQS - 1).T], axis=1)


def permutation_pvalues(p_target, p_null):
    """1 - percentile(strict) of the target among the 1,024."""
    return 1.0 - (p_null < p_target[:, None]).sum(1) / p_null.shape[1]


def detection_threshold(cm):
    """theta: product over keys of the largest off-diagonal rate of the confusion matrix."""
    cm = np.asarray(cm, float)
    return float(np.prod([np.delete(r, i).max() / r.sum() for i, r in enumerate(cm)]))


def bh_reject(p, alpha=FDR_ALPHA):
    order = np.argsort(p, kind="mergesort")
    passing = np.flatnonzero(p[order] <= np.arange(1, p.size + 1) / p.size * alpha)
    out = np.zeros(p.size, bool)
    if passing.size:
        out[order[:passing[-1] + 1]] = True
    return out


def merge_detections(det, tscl):
    """collapse each run of consecutive detections (with its
    off-by-one, a run of 3 or more keeps 2), then merge detections within tscl samples
    into one at their median."""
    r = det.astype(int).copy()
    for m in re.finditer("1+", "[" + "".join(map(str, r)) + "]"):
        a, b = m.start(), m.end() - 1
        if b > a:
            r[a:b] = 0
            c = (a + b) // 2
            if c - 1 > 0 and r[c - 1] == 0:
                r[c] = 1
    for jj in np.flatnonzero(r):
        lo = max(jj - tscl + 1, 0)
        w = np.flatnonzero(r[lo:jj + 1])
        if w.size:
            r[lo:jj + 1] = 0
            r[lo + int(np.median(w))] = 1
    return r.astype(bool)


def windows(X, bounds, tscl, max_values=5e7):
    """Yield (end indices, windows resampled to 5 points) for windows inside one segment.

    Chunks hold at most 4,000 windows and about max_values samples x features (400 MB),
    so that long windows do not take tens of GB. Each window is processed on its own, so
    the chunking does not change the results.
    """
    length = SEQ_LEN * tscl
    chunk = int(max(1, min(4000, max_values // (length * X.shape[1]))))
    ends = np.concatenate([np.arange(a + length - 1, b) for a, b in bounds] + [np.zeros(0, int)])
    for i in range(0, ends.size, chunk):
        sel = ends[i:i + chunk]
        w = X[sel[:, None] + np.arange(-length + 1, 1)[None], :]
        yield sel, (w if tscl == 1 else resample(w, SEQ_LEN, axis=1))


def detect(est, X, bounds, tscl, theta, seqs=TARGET_IDX):
    """Detections (time indices) of each sequence in `seqs` for one replay duration.

    theta gate -> p-value against the 1,024 sequences -> BH-FDR across the tested windows
    of the whole block (per sequence) -> merging.
    """
    pv, ends = [], []
    for sel, w in windows(X, bounds, tscl):
        win = rest_proba(est, w.reshape(-1, w.shape[2])).reshape(len(sel), SEQ_LEN, len(KEYS))
        null = null_probabilities(win)
        if len(seqs) > len(TARGETS):          # all sequences: rank each row once
            rank = np.empty(null.shape, np.int32)
            rank[np.arange(len(sel))[:, None], np.argsort(null, 1, kind="stable")] = \
                np.arange(null.shape[1])
            p = (1.0 - rank[:, seqs] / null.shape[1]).astype(np.float32)
            p[null[:, seqs] <= theta] = 1.0
        else:
            p = np.ones((len(sel), len(seqs)), np.float32)
            for j, s in enumerate(seqs):
                gate = null[:, s] > theta
                p[gate, j] = permutation_pvalues(null[gate, s], null[gate])
        pv.append(p)
        ends.append(sel)
    if not pv:                                  # no window fits in any segment
        return [np.zeros(0, int) for _ in seqs]
    pv, ends = np.concatenate(pv), np.concatenate(ends)
    out = []
    for j in range(len(seqs)):
        tested = pv[:, j] < 1
        det = np.zeros(len(X), bool)
        det[ends[tested]] = bh_reject(pv[tested, j])
        out.append(np.flatnonzero(merge_detections(det, tscl)))
    return out


def rates(est, X, bounds, theta, tscls=TSCLS):
    """(3 targets, n durations) replay rates per second."""
    return np.array([[d.size * SFREQ / len(X) for d in detect(est, X, bounds, t, theta)]
                     for t in tscls]).T


def run_subject(path, X_tr, y_tr, rests):
    """Train the decoder and detect replay in every rest period; save to `path`.

    rests: {"pre"|"inter"|"post": (X (n_times, n_features), bounds)}.
    """
    keep = correct_sequence_mask(y_tr)
    dec = train_decoder(X_tr[keep], y_tr[keep])
    if dec is None:
        print(f"{path.parent.name}: no decoder beat its permutation null, skipped")
        return None
    out = {k: v for k, v in dec.items() if k != "estimator"}
    out["params"] = np.array(dec["params"], dtype=object)
    for label, (X, bounds) in rests.items():
        out[f"{label}_rates"] = rates(dec["estimator"], X, bounds, dec["theta"])
    np.savez_compressed(path, **out)
    i50 = TSCLS.index(2)
    print(f"{path.parent.name}: decoder {dec['name']}, BA "
          f"{np.mean(np.diag(dec['cv_confusion']) / dec['cv_confusion'].sum(1)):.3f}; forward 50 ms "
          + " ".join(f"{l} {out[f'{l}_rates'][0, i50]:.2f}" for l in rests), flush=True)
    return dec


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
COLOURS = {"pre": "#5aa9e6", "inter": "#3b3bb3", "post": "#b44fd6", "pre10": "#e53e3e",
           "forward": "#3b3bb3", "reverse": "#38a169", "control": "#a0aec0"}
MARKERS = {"pre": "s", "inter": "o", "post": "^", "pre10": "D", "forward": "o",
           "reverse": "^", "control": "s"}
LABELS = {"pre": "Pre-training Rest", "inter": "Inter-practice Rest",
          "post": "Post-training Rest", "pre10": "Pre-training Rest, 10-s blocks",
          "forward": "Forward 41324", "reverse": "Reverse 42314", "control": "Control 33433"}
DURATIONS = np.array(TSCLS) * SEQ_LEN * 1000 / SFREQ


def pstr(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def bracket(ax, x1, x2, y, text):
    h = 0.02 * np.diff(ax.get_ylim())[0]
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color="0.3", lw=.9)
    ax.text((x1 + x2) / 2, y + h * .4, text, ha="center", va="bottom", fontsize=8)


def curves_panel(ax, series, sig_pairs=()):
    """Paper-style Figure 2B: evenly spaced durations, smoothed means, 95% bands.

    series: {key of COLOURS: (n_subj, n_durations)}; sig_pairs: [(a, b)] keys compared
    with paired t-tests at each duration (BH-FDR), marked by squares on top.
    """
    x = np.arange(len(DURATIONS))
    xf = np.linspace(0, x[-1], 400)
    for k, arr in series.items():
        m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax.fill_between(xf, np.maximum(PchipInterpolator(x, m - 1.96 * se)(xf), 0),
                        PchipInterpolator(x, m + 1.96 * se)(xf), color=COLOURS[k], alpha=.22, lw=0)
        ax.plot(xf, PchipInterpolator(x, m)(xf), color=COLOURS[k], lw=1.6)
        ax.plot(x, m, MARKERS[k], color=COLOURS[k], mec="k", mew=.5, ms=6, ls="none",
                label=f"{LABELS[k]} (n = {len(arr)})")
    top = ax.get_ylim()[1]
    for i, (a, b) in enumerate(sig_pairs):
        p = np.array([ttest_rel(series[a][:, t], series[b][:, t])[1] for t in x])
        sig = bh_reject(np.nan_to_num(p, nan=1.0))
        ax.plot(x[sig], np.full(sig.sum(), top * (1.04 + .05 * i)), "s", ms=4, color=COLOURS[a],
                label=f"{a} vs {b}, paired t, FDR p < .05")
    ax.set_ylim(0, top * 1.14)
    ax.set_xticks(x, [f"{d:.0f}" for d in DURATIONS], rotation=-90)
    ax.set_xlim(-.3, len(x) - .7)
    for xi in x:
        ax.axvline(xi, color="0.9", lw=.8, zorder=0)
    ax.set_xlabel("Replay duration (ms)")
    ax.set_ylabel("Replays per second")
    ax.legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1, .7))


def dots_panel(ax, values, keys, names):
    """Per-participant values of several conditions with paired t-tests (later - earlier)."""
    rng = np.random.RandomState(0)
    ticks = []
    for i, k in enumerate(keys):
        v = values[:, i]
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.scatter(i + rng.uniform(-.08, .08, len(v)), v, s=18, color=COLOURS[k], alpha=.6)
        ax.errorbar(i + .25, m, 1.96 * se, fmt="o", color=COLOURS[k], capsize=4)
        ticks.append(f"{names[i]}\n{m:.2f} ± {se:.2f}")
    top = values.max()
    pairs = [(i, i + 1) for i in range(len(keys) - 1)] + [(0, len(keys) - 1)]
    for j, (a, b) in enumerate(pairs):
        t, p = ttest_rel(values[:, b], values[:, a])
        bracket(ax, a, b, top * (1.06 + .1 * j), f"t = {t:.2f}, {pstr(p)}")
    ax.set_ylim(0, top * 1.45)
    ax.set_xticks(range(len(keys)), ticks)


def load_group(variant):
    files = sorted((RESULTS / variant).glob("sub-*/replay.npz"))
    return [f.parent.name for f in files], [np.load(f, allow_pickle=True) for f in files]
