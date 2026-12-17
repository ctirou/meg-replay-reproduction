"""Kurth-Nelson et al. (2016) dataset: sessions, MEG reading and preprocessing, classifiers, correlation sequenceness
and TDLM, as in the original MATLAB code."""
import csv
import os
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import lfilter, resample_poly
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'   # sessions.csv, channels_used.txt, uniquePerms.mat and behavior/sessionNN.mat
RAW = Path(os.environ.get('KN_RAW', HERE / 'data' / 'raw'))   # OSF pa958 archives extracted: raw/YYYYMMDD/*.ds
OUT = Path(os.environ.get('KN_OUT', HERE / 'output'))

FS_RAW = 600
SMOOTH = 6                           # 600 -> 100 Hz, 10 ms per sample
TRAIN_SAMPLE = 21                    # sample 21 after the picture event (the paper's "200 ms")
L1 = np.round(np.arange(1, 11) * 1e-3, 3)
L1_FIXED = 0.006
TRAIN_TIMES = np.arange(10, 41)      # 100 ... 400 ms, for the training-time sweep
LAGS = np.arange(1, 61)              # 10 ... 600 ms
LAG40 = 3
ALPHA_PERIOD = 10                    # 10 Hz alpha control for TDLM, in samples


# ---------------------------------------------------------------- sessions

def sessions():
    rows = []
    with open(DATA / 'sessions.csv') as f:
        for r in csv.DictReader(f):
            if r['included'] != '1':
                continue
            rows.append(dict(session=int(r['session']), subject=r['subject'],
                             merged_with=int(r['merged_with_session']) if r['merged_with_session'] else None,
                             folder=r['osf_archive'].replace('.7z', ''), ds=r['ds_basename'],
                             task_runs=[int(x) for x in r['task_runs'].split()],
                             localizer_run=int(r['localizer_run'])))
    return rows


def subjects():
    """[(subject, [first session, second session])]"""
    ses = sessions()
    return [(s['subject'], [s['session']] + [t['session'] for t in ses if t['merged_with'] == s['session']])
            for s in ses if s['merged_with'] is None]


def behavior(n):
    return sio.loadmat(DATA / 'behavior' / f'session{n}.mat', simplify_cells=True)


def unique_perms():
    return np.asarray(sio.loadmat(DATA / 'uniquePerms.mat')['uniquePerms'], dtype=int)


# ---------------------------------------------------------------- MEG

def read_run(ses, run):
    import mne
    mne.set_log_level('error')
    raw = mne.io.read_raw_ctf(str(RAW / ses['folder'] / f"{ses['ds']}_{run:02d}.ds"), system_clock='ignore')
    names = {c.split('-')[0]: c for c in raw.ch_names}
    chans = [l.strip() for l in open(DATA / 'channels_used.txt') if l.strip()]
    X = raw.get_data(picks=[names[c] for c in chans])
    stim = raw.get_data(picks=['UPPT001'])[0]
    idx = np.where(np.diff(np.r_[stim[0], stim]) < 0)[0]       # falling edges ('UPPT001_down')
    return X, np.rint(stim[idx - 1]).astype(int), idx / FS_RAW


def downsample(X, crop_sec):
    n = int(round(crop_sec * FS_RAW))
    return resample_poly(X[:, :n], 1, SMOOTH, axis=1, window=('kaiser', 5.0)), (np.arange(n) / FS_RAW)[::SMOOTH]


def highpass(X, a):
    return lfilter([1 - a, a - 1], [1, a - 1], X, axis=-1)


def prctile95(x):
    return np.percentile(np.abs(x).ravel(), 95, method='hazen')


def art_to_zero(X):
    mad = np.median(np.abs(X - np.median(X, 0)), 0)
    mask = np.ones_like(X)
    mask[np.abs(X) > 7 * mad] = np.nan
    full = np.apply_along_axis(lambda c: np.convolve(c, np.ones(10)), 0, mask)
    X = X * full[5:5 + len(X)] / 10
    X[np.isnan(X)] = 0
    return X


def localizer(ses, beh):
    X, val, t_ev = read_run(ses, ses['localizer_run'])
    is_pic = np.isin(val, np.arange(11, 102, 10))
    pic_time, pic_stim = t_ev[is_pic], (val[is_pic] - 1) // 10
    mapping = list(np.ravel(beh['stimulusMapping']))
    states = np.array([mapping.index(s) + 1 for s in pic_stim])
    Xd, t = downsample(X, pic_time[-1] + 3)
    pic = np.abs(pic_time[:, None] - t[None]).argmin(1)
    isi = np.asarray(np.ravel(beh['lci']['isi_upright_ms']), float)
    null_idx = pic - np.ceil(isi / 10).astype(int)
    return highpass(Xd, 10 / 2000), pic, null_idx, states


def planning_trials(ses, beh):
    think = np.ravel(beh['task']['thinkTime_ms'])
    out = []
    for run in ses['task_runs']:
        X, val, t_ev = read_run(ses, run)
        Xd, t = downsample(X, t_ev[val == 2].max())
        for pt in t_ev[val == 169]:
            start = int(np.abs(pt - t).argmin())
            n = int(np.floor(min(60000, think[len(out)]) * 0.6 / SMOOTH))
            d = highpass(Xd[:, start:start + n + 1], 40 / 2000).T
            d = art_to_zero(d)
            out.append(d / prctile95(d))
    return out


# ---------------------------------------------------------------- classifiers

def fit_l1(X, y, lam):
    clf = LogisticRegression(l1_ratio=1.0, C=1.0 / (len(y) * lam), solver='liblinear',
                             tol=1e-8, max_iter=100000, intercept_scaling=1000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        clf.fit(X, y)
    return clf.coef_.ravel(), clf.intercept_[0]


def train(data, null, states, lam):
    """6 one-vs-rest models (object k vs other objects and null samples) -> betas (6, chan), intercepts (6,)"""
    X = np.vstack([data, null])
    fits = [fit_l1(X, np.r_[states == k, np.zeros(len(null))].astype(int), lam) for k in range(1, 7)]
    return np.array([f[0] for f in fits]), np.array([f[1] for f in fits])


def predict(d, betas, icpt):
    """d: samples x chan; betas: (pages, 6, chan) -> probabilities samples x 6 x pages"""
    z = np.einsum('tc,pkc->tkp', d, betas) + icpt.T[None]
    return 1 / (1 + np.exp(-z))


def cv_folds(states, rng):
    idx = {c: rng.permutation(np.where(states == c)[0]) for c in range(1, 7)}
    n_min = min(len(v) for v in idx.values())
    folds = []
    for f in range(n_min):
        test = []
        for v in idx.values():
            k = len(v) - (n_min - 1)
            test += [v[(f * k + i) % len(v)] for i in range(k)]
        test = np.array(sorted(set(test)))
        folds.append((np.setdiff1d(np.arange(len(states)), test), test))
    return folds


# ---------------------------------------------------------------- sequenceness

def transitions():
    """Forward and backward (2 x 6 arrays: column j = the two predecessors / successors of state j)
    for the true structure and its 28 relabellings."""
    fwd = np.array([[6, 1, 2, 3, 4, 5], [3, 4, 5, 6, 1, 2]])
    bwd = np.array([[2, 3, 4, 5, 6, 1], [5, 6, 1, 2, 3, 4]])
    out = []
    for rp in unique_perms():
        f, b = np.zeros((2, 6), int), np.zeros((2, 6), int)
        for i in range(6):
            for r in range(2):
                f[r, fwd[r] == rp[i]] = i + 1
                b[r, bwd[r] == rp[i]] = i + 1
        out.append((f[:, rp - 1] - 1, b[:, rp - 1] - 1))
    return out


def correlation_sequenceness(rd, structures):
    """Kurth-Nelson et al. (sequenceness.m): for each lag, Pearson correlation between every state's
    probability and the mean of its predecessors (forward) or successors (backward) L samples earlier,
    pooled over the 6 states. rd: samples x 6 -> fwd - bwd, (29, 60)."""
    n = len(rd)
    j = np.arange(6)
    out = np.zeros((len(structures), len(LAGS)))
    for il, L in enumerate(LAGS):
        x, y = rd[L:], rd[:n - L]
        N = x.size
        C, G, s = x.T @ y, y.T @ y, y.sum(0)
        Sx, Sxx = x.sum(), (x ** 2).sum()
        for i, (f, b) in enumerate(structures):
            r = []
            for p, q in (f, b):
                Sy = 0.5 * (s[p] + s[q]).sum()
                Syy = 0.25 * (G[p, p] + 2 * G[p, q] + G[q, q]).sum()
                Sxy = 0.5 * (C[j, p] + C[j, q]).sum()
                r.append((N * Sxy - Sx * Sy) / np.sqrt((N * Sxx - Sx ** 2) * (N * Syy - Sy ** 2)))
            out[i, il] = r[0] - r[1]
    return out


def transition_matrices():
    succ = np.array([[2, 3, 4, 5, 6, 1], [5, 6, 1, 2, 3, 4]]) - 1
    tf = np.zeros((6, 6))
    for i in range(6):
        tf[i, succ[:, i]] = 1
    return [tf[np.ix_(rp - 1, rp - 1)] for rp in unique_perms()]


def tdlm(rd, alpha_period, tfs):
    """TDLM (Liu et al. 2021) on one trial -> fwd - bwd, (29, 60).
    Stage 1: regress rd(t) on rd(t - L) (+ rd(t - L -+ k * alpha_period)) and a constant.
    Stage 2: regress the 6 x 6 betas on [T, T', I, 1]."""
    n = len(rd)

    def lagged(L):
        out = np.zeros_like(rd)
        out[L:] = rd[:n - L]
        return out

    B = np.zeros((len(LAGS), 36))
    for il, L in enumerate(LAGS):
        lags = [L]
        if alpha_period:
            lags += sorted({L + k * alpha_period for k in range(-6, 7) if k} & set(LAGS.tolist()))
        X = np.hstack([lagged(l) for l in lags] + [np.ones((n, 1))])
        B[il] = np.linalg.solve(X.T @ X, X.T @ rd)[:6].ravel()
    out = []
    for tf in tfs:
        p = np.linalg.pinv(np.column_stack([tf.ravel(), tf.T.ravel(), np.eye(6).ravel(), np.ones(36)]))
        out.append((p[0] - p[1]) @ B.T)
    return np.array(out)


# ---------------------------------------------------------------- group statistics

def subject_means(per_session):
    """{session: trials x ...} -> subjects x ... (mean over all trials of the subject's sessions)"""
    return np.stack([np.concatenate([per_session[s] for s in ss]).mean(0) for _, ss in subjects()])


def group(S):
    """S: subjects x 29 structures x 60 lags. Threshold as in the paper: max over the 28 relabellings
    of |group mean|, per lag and over lags."""
    perlag = np.abs(S[:, 1:].mean(0)).max(0)
    return dict(mean=S[:, 0].mean(0), sem=S[:, 0].std(0, ddof=1) / np.sqrt(len(S)),
                perlag=perlag, peak=perlag.max())
