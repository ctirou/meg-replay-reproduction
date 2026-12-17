"""Shared pieces of the replay detection of Buch et al. 2021 (Cell Reports 35:109193), for the buch_ scripts.

This is not TDLM. A support vector machine decodes the four keys from practice keypresses. At rest, every window of
5 x tscl samples is compressed to 5 time points and decoded, which gives a (5 positions, 4 keys) probability matrix per
window. The probability of a 5-item sequence is the product of its key probabilities over the 5 positions, and the
trained sequence (41324) is detected in a window when its probability is
  1. above theta, the product of the decoder's maximum off-diagonal confusion rates (the chance of decoding it by error),
  2. extreme among the 1,024 possible 5-key sequences, with Benjamini-Hochberg across the tested windows,
and detections closer than the replay duration are merged. The result is a replay rate (detections per second) for each
replay duration, 5 x tscl x 5 ms.

Ported from data_buch (buch_base.py, preprocessing_replay_Buch.py, decode_and_test_replay_Buch.py). The paths are the
project ones, and the authors' code rules ([repo] github.com/hcps-ninds/Replay) are the default: their duplicate-merging
rule, the first 20 s of pre-training rest dropped, and the 16 durations of Figure 2B.

The decoding of the windows (decode_windows) is kept apart from the detection (detect_from_proba), so that the
circular-shift null of buch_stats_circular.py shifts the decoded probabilities and reuses the detection as is.
"""
import os
import time
import numpy as np
import pandas as pd
import mne
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from pathlib import Path
import warnings
# SVC(probability=True) is deprecated since scikit-learn 1.9 (removed in 1.11) but kept: it is the probability model of
# the authors' code, which the suggested CalibratedClassifierCV replacement does not reproduce (see build_pipeline)
warnings.filterwarnings('ignore', message='The `probability` parameter was deprecated', category=FutureWarning)
from buch_base import (SFREQ, L_FREQ, H_FREQ, NOTCH, ICA_N_COMPONENTS, RANDOM_STATE,
                       TRAINED_SEQ, REVERSE_SEQ, CONTROL_SEQ, KEYS, SEQ_LEN, TSCL_ALL,
                       PRE_REST_CROP_S, FDR_ALPHA, all_sequences, null_probabilities, detection_threshold,
                       permutation_pvalues, bh_reject, dedupe_detections,
                       merge_detections_original, replay_rate, sliding_resampled,
                       valid_window_mask, correct_sequence_mask)

# ds006502 (Buch et al.), MEG1: 6-min rest, 12-min training, 6-min rest = runs 1, 2, 3
# BUCH_BIDS environment variable: the BIDS dataset (OpenNeuro ds006502); BUCH_DERIV: where every script writes its
# results, BUCH_BIDS/derivatives by default
BUCH_BIDS = Path(os.environ.get('BUCH_BIDS', '/path/to/buch_dataset'))
BUCH_DERIV = Path(os.environ.get('BUCH_DERIV', BUCH_BIDS / 'derivatives'))
BUCH_SUBJS = [f'sub-{i:02d}' for i in range(1, 32)]
BUCH_SESSION = 'meg1'
RUN_PRE_REST, RUN_TRAINING, RUN_POST_REST = '1', '2', '3'

REST_LABELS = ('pre', 'inter', 'post')
TARGETS = {'forward': TRAINED_SEQ, 'reverse': REVERSE_SEQ, 'control': CONTROL_SEQ}
TSCLS = TSCL_ALL # replay durations of Figure 2B, 25 ms to 2.5 s
GAZE_PREFIXES = ('UADC009', 'UADC010') # eye-tracker gaze X / Y, the EOG proxies (no ECG or EOG channel)
ZCA_REG = 0.05 # diagonal loading of the per-block whitening, fraction of the mean eigenvalue (MNE's LCMV default)
PLAY_CONDS = ('practice', 'stacked')
PLAY_HALF = 20 # 200-ms segments around each keypress: 20 samples each side at 200 Hz, so a 41324 spans 1 s
N_FOLDS = 6 # blocks of consecutive practice trials, for out-of-sample decoding of the practice data

def tscl_to_ms(tscls):
    ''' Replay duration in ms of each tscl: 5 positions x tscl samples at 200 Hz.'''
    return np.asarray(tscls) * SEQ_LEN * 1000 / SFREQ

# --------------------------------------------------------------------------------------
# Paths, events and preprocessing
# --------------------------------------------------------------------------------------
def meg_path(subject, run, task):
    return BUCH_BIDS / subject / f'ses-{BUCH_SESSION}' / 'meg' / f'{subject}_ses-{BUCH_SESSION}_task-{task}_run-{run}_meg.ds'

def load_events(subject):
    ''' BIDS events.tsv of the training run, onsets in s from the start of the recording.'''
    fname = BUCH_BIDS / subject / f'ses-{BUCH_SESSION}' / 'meg' / f'{subject}_ses-{BUCH_SESSION}_task-training_run-{RUN_TRAINING}_events.tsv'
    events = pd.read_csv(fname, sep='\t')
    events['trial_number'] = events['trial_number'].astype(int)
    return events

def keypress_table(events):
    ''' KeyDown events only, with the key id and the onset in s.'''
    kp = events[events['event_type'] == 'KeyDown'].copy()
    kp['key'] = kp['keypress_id'].astype(int)
    kp['onset'] = kp['onset'].astype(float)
    return kp.reset_index(drop=True)

def trial_bounds(events, start, stop):
    ''' {trial_number: (onset start, onset stop)} in s, for StartPractice/StopPractice or StartRest/StopRest.'''
    starts = dict(events.loc[events['event_type'] == start, ['trial_number', 'onset']].values)
    stops = dict(events.loc[events['event_type'] == stop, ['trial_number', 'onset']].values)
    return {int(trial): (float(starts[trial]), float(stops[trial])) for trial in sorted(starts) if trial in stops}

def read_raw_ctf(path, verbose):
    ''' Reads a CTF run, tolerating the EEG-coordinate failure of most subjects
    ("No coordinate transformation available for EEG position data").'''
    try:
        return mne.io.read_raw_ctf(path, preload=True, verbose=verbose)
    except RuntimeError as err:
        if 'EEG position' not in str(err):
            raise
        import mne.io.ctf.info as ctf_info
        original = ctf_info._add_eeg_pos
        ctf_info._add_eeg_pos = lambda eeg, t, info: None
        try:
            raw = mne.io.read_raw_ctf(path, preload=True, verbose=verbose)
        finally:
            ctf_info._add_eeg_pos = original
        return raw.pick(['meg', 'ref_meg', 'stim', 'misc'])

def clean_run(subject, run, task, ica_fname, jobs, verbose):
    ''' Paper recipe: band-pass 1-100 Hz and notch 60 Hz on MEG channels, FastICA on 15 PCA components with the ECG
    (synthetic, from the MEG array) and EOG (gaze channels) components removed, downsampling to 200 Hz. The paper chose
    the components by eye; here the automatic proposals are accepted, and the ICA is saved for a later review.'''
    raw = read_raw_ctf(meg_path(subject, run, task), verbose)
    picks = mne.pick_types(raw.info, meg=True, ref_meg=True, exclude='bads')
    raw.notch_filter(NOTCH, picks=picks, n_jobs=jobs, verbose=verbose)
    raw.filter(L_FREQ, H_FREQ, picks=picks, n_jobs=jobs, fir_design='firwin', verbose=verbose)
    # gaze channels retyped as EOG, so that find_bads_eog can use them
    eog_chs = sorted(ch for ch in raw.ch_names if ch.startswith(GAZE_PREFIXES))
    if eog_chs:
        raw.set_channel_types({ch: 'eog' for ch in eog_chs}, verbose=verbose)
    ica = mne.preprocessing.ICA(n_components=ICA_N_COMPONENTS, method='fastica', max_iter=1000, random_state=RANDOM_STATE)
    ica.fit(raw, picks=mne.pick_types(raw.info, meg=True, ref_meg=False, exclude='bads'), verbose=verbose)
    ecg_indices, eog_indices = [], []
    try:
        ecg_indices, _ = ica.find_bads_ecg(raw, method='correlation', threshold='auto', verbose=verbose)
    except Exception as err:
        print(f"{subject} run-{run}: ECG detection failed: {err}")
    if eog_chs:
        try:
            eog_indices, _ = ica.find_bads_eog(raw, ch_name=eog_chs, verbose=verbose)
        except Exception as err:
            print(f"{subject} run-{run}: EOG detection failed: {err}")
    ica.exclude = sorted(set(ecg_indices) | set(eog_indices))
    print(f"{subject} run-{run}: excluded ICA components {ica.exclude}")
    ica.save(ica_fname, overwrite=True, verbose=verbose)
    ica.apply(raw, verbose=verbose)
    raw.resample(SFREQ, n_jobs=jobs, verbose=verbose)
    return raw.pick(mne.pick_types(raw.info, meg=True, ref_meg=False))

# --------------------------------------------------------------------------------------
# Per-block ZCA whitening, the sensor-level stand-in for the per-block LCMV beamformers of the paper
# --------------------------------------------------------------------------------------
def zca_matrix(data):
    ''' Regularised C^(-1/2) of (n_times, n_channels) centred data.'''
    cov = np.cov(data, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0, None) + ZCA_REG * evals.mean()
    return (evecs / np.sqrt(evals)) @ evecs.T

def whiten_blocks(data, blocks):
    ''' Whitens each [start, stop) sample block of (n_times, n_channels) data with its own covariance. Samples outside
    every block (before the first practice trial, after the last rest) are whitened with the covariance of the whole recording.'''
    out = np.empty_like(data)
    covered = np.zeros(len(data), bool)
    for a, b in blocks:
        a, b = max(a, 0), min(b, len(data))
        if b - a < 2 * data.shape[1]:
            continue # too short to estimate a covariance, left to the fallback
        seg = data[a:b] - data[a:b].mean(0)
        out[a:b] = seg @ zca_matrix(seg)
        covered[a:b] = True
    if (~covered).any():
        rest = data[~covered] - data[~covered].mean(0)
        out[~covered] = rest @ zca_matrix(data - data.mean(0))
    return out

def whitened_copy(raw, blocks):
    out = raw.copy()
    out._data = whiten_blocks(out.get_data().T, blocks).T
    return out

def training_blocks(events, sfreq):
    ''' Sample bounds of every practice trial and every inter-practice rest, the blocks of the per-block whitening.'''
    blocks = []
    for start, stop in [('StartPractice', 'StopPractice'), ('StartRest', 'StopRest')]:
        for a, b in trial_bounds(events, start, stop).values():
            blocks.append((int(round(a * sfreq)), int(round(b * sfreq))))
    return sorted(blocks)

# --------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------
class SourceCombiner(BaseEstimator, TransformerMixin):
    ''' Averages each epoch over +/- win samples around the keypress ([repo] custom_pipeline_steps.py). At 200 Hz the
    paper's dt = [5, 10, 25] spans +/- 25, 50 and 125 ms. Dropped when scoring rest data (rest_proba), where each time
    point is classified on its own.'''
    def __init__(self, win=5):
        self.win = win
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        t0 = X.shape[2] // 2
        return X[:, :, t0 - self.win: t0 + self.win + 1].mean(axis=2)

def _proba_predictions(estimator, X):
    return np.asarray(estimator.classes_)[np.argmax(estimator.predict_proba(X), axis=1)]

def score_f1(estimator, X, y):
    return f1_score(y, _proba_predictions(estimator, X), average='macro')

def score_balanced_accuracy(estimator, X, y):
    ''' Mean per-key accuracy ([repo] proba_pred_bal_accuracy).'''
    pred = _proba_predictions(estimator, X)
    return float(np.mean([np.mean(pred[y == k] == k) for k in np.unique(y)]))

def score_weighted_accuracy(estimator, X, y):
    ''' Per-key accuracy weighted by [2/7, 2/7, 2/7, 1/7]: key 4 appears twice in 41324.'''
    pred = _proba_predictions(estimator, X)
    keys = np.unique(y)
    acc = np.array([np.mean(pred[y == k] == k) for k in keys])
    return float(np.array([2 / 7, 2 / 7, 2 / 7, 1 / 7])[keys - 1].dot(acc))

CRITERIA = {'F1': score_f1, 'BA': score_balanced_accuracy, 'WBA': score_weighted_accuracy}

def build_grid(n_keypresses, grid='usable'):
    ''' Hyper-parameter grid of the STAR Methods (420 configurations). 'usable' keeps gamma = 1/(2N) only: at 272 sensors
    the paper's other values (0.05, 0.1, 0.5, 1) collapse the RBF kernel and the decoder predicts key 4 only (84 configurations).'''
    params = {'feature__win': [5, 10, 25],
              'scaler__with_centering': [True, False],
              'scaler__with_scaling': [True, False],
              'svc__C': [0.1, 0.5, 1, 10, 50, 100, 1000],
              'svc__gamma': [1.0 / (2 * n_keypresses)]}
    if grid == 'paper':
        params['svc__gamma'] = [0.05, 1.0 / (2 * n_keypresses), 0.1, 0.5, 1]
    return params

def build_pipeline():
    return Pipeline(steps=[
        ('feature', SourceCombiner()),
        ('sampler', RandomOverSampler(random_state=RANDOM_STATE)),
        ('scaler', RobustScaler()),
        # the authors' decoder: libsvm's own probabilities, one sigmoid per pair of keys fitted on internal 5-fold
        # cross-validation, then pairwise coupling. CalibratedClassifierCV(SVC, method='sigmoid', ensemble=False), the
        # replacement scikit-learn suggests, fits one sigmoid per key on the one-vs-rest decisions instead: its
        # probabilities are flatter, which changes the theta gate and the detections at every duration
        ('svc', SVC(kernel='rbf', shrinking=False, probability=True, tol=1e-3, cache_size=1000, class_weight=None,
                    decision_function_shape='ovr', random_state=RANDOM_STATE))])

def train_order(n):
    ''' Fixed shuffle of the keypresses, so that the 5-keypress sequences do not align with the folds.'''
    return np.random.RandomState(RANDOM_STATE).permutation(n)

def fit_decoder(params, X, y):
    ''' Refits a decoder from saved hyper-parameters, on the same shuffled training data as the search (every random step
    is seeded, so this is the estimator GridSearchCV refitted).'''
    order = train_order(len(y))
    return build_pipeline().set_params(**params).fit(X[order], y[order])

def rest_proba(fitted, X2d):
    ''' predict_proba of (n_samples, n_channels) data, bypassing the keypress averaging, columns ordered as KEYS.'''
    proba = fitted.named_steps['svc'].predict_proba(fitted.named_steps['scaler'].transform(X2d))
    order = [list(fitted.named_steps['svc'].classes_).index(k) for k in KEYS]
    return proba[:, order]

def _libsvm_coupling(r, n_classes):
    ''' libsvm's multiclass_probability (Wu, Lin and Weng 2004, method 2), vectorised over samples: class probabilities
    from (n, k, k) pairwise probabilities r[:, i, j] = P(i | i or j). Each sample runs libsvm's updates in the same
    order and stops at its own convergence, so the result is libsvm's to rounding.'''
    n, k = len(r), n_classes
    Q = -r.transpose(0, 2, 1) * r                         # Q[t][j] = -r[j][t] * r[t][j]
    idx = np.arange(k)
    Q[:, idx, idx] = (r.transpose(0, 2, 1) ** 2).sum(2) - (r[:, idx, idx] ** 2)  # Q[t][t] = sum_{j != t} r[j][t]^2
    p = np.full((n, k), 1.0 / k)
    active = np.ones(n, bool)
    eps = 0.005 / k
    for _ in range(max(100, k)):
        Qp = np.einsum('ntj,nj->nt', Q, p)
        pQp = (p * Qp).sum(1)
        active &= np.abs(Qp - pQp[:, None]).max(1) >= eps
        if not active.any():
            break
        a = np.flatnonzero(active)
        pa, Qpa, pQpa, Qa = p[a], Qp[a], pQp[a], Q[a]
        for t in range(k):
            diff = (-Qpa[:, t] + pQpa) / Qa[:, t, t]
            pa[:, t] += diff
            pQpa = (pQpa + diff * (diff * Qa[:, t, t] + 2 * Qpa[:, t])) / (1 + diff) / (1 + diff)
            Qpa = (Qpa + diff[:, None] * Qa[:, t, :]) / (1 + diff)[:, None]
            pa /= (1 + diff)[:, None]
        p[a] = pa
    return p

def fast_rest_proba(fitted, X_check=None, atol=1e-7):
    ''' A drop-in for rest_proba(fitted, .) that computes the RBF kernel with matrix products (BLAS) instead of libsvm's
    per-sample loop, which is ~10-50x faster on many windows. The one-vs-one SVC decisions, libsvm's pairwise sigmoids
    (probA_, probB_, clipped to [1e-7, 1 - 1e-7]) and its pairwise coupling are those of svm_predict_probability. With
    X_check, (n, n_channels) data, the fast probabilities are checked against rest_proba, and rest_proba is returned
    instead (with a warning) if they differ or if the decoder is not the one this reproduces (RBF SVC, probability=True).
    Returns a function of (n_samples, n_channels) data giving (n_samples, 4) probabilities ordered as KEYS.'''
    slow = lambda X2d: rest_proba(fitted, X2d)
    scaler, svc = fitted.named_steps['scaler'], fitted.named_steps['svc']
    try:
        supported = (isinstance(svc, SVC) and svc.probability and svc.kernel == 'rbf' and len(svc.classes_) > 2
                     and svc.probA_.size == len(svc.classes_) * (len(svc.classes_) - 1) // 2)
    except AttributeError:
        supported = False
    if not supported:
        print("fast_rest_proba: decoder not supported, falling back to libsvm (rest_proba).")
        return slow

    sv = np.ascontiguousarray(svc.support_vectors_, dtype=np.float64)
    gamma = float(svc._gamma)
    gsv_sq = gamma * np.einsum('ij,ij->i', sv, sv)
    n_classes = len(svc.classes_)
    bounds = np.r_[0, np.cumsum(svc.n_support_)]
    # one-vs-one weights, libsvm's layout: for the pair (i, j), the support vectors of class i are weighted by
    # dual_coef_[j - 1] and those of class j by dual_coef_[i]
    pairs = [(i, j) for i in range(n_classes) for j in range(i + 1, n_classes)]
    W = np.zeros((len(sv), len(pairs)))
    for p, (i, j) in enumerate(pairs):
        W[bounds[i]:bounds[i + 1], p] = svc._dual_coef_[j - 1, bounds[i]:bounds[i + 1]]
        W[bounds[j]:bounds[j + 1], p] = svc._dual_coef_[i, bounds[j]:bounds[j + 1]]
    intercept = svc._intercept_
    prob_a, prob_b = np.asarray(svc.probA_, float), np.asarray(svc.probB_, float)
    rows, cols = np.array(pairs).T
    order = [list(svc.classes_).index(k) for k in KEYS]

    def fast(X2d):
        Xs = np.asarray(scaler.transform(X2d), dtype=np.float64)
        # K = exp(-gamma |x - sv|^2), with |x - sv|^2 = |x|^2 + |sv|^2 - 2 x.sv
        K = Xs @ sv.T
        K *= 2 * gamma
        K -= gamma * np.einsum('ij,ij->i', Xs, Xs)[:, None]
        K -= gsv_sq[None, :]
        np.minimum(K, 0, out=K)
        np.exp(K, out=K)
        ovo = K @ W + intercept               # libsvm's decision values, positive for the first class of the pair
        # sigmoid_predict: P(i | i or j) = 1 / (1 + exp(A f + B)), in libsvm's two numerically stable branches
        fApB = ovo * prob_a + prob_b
        with np.errstate(over='ignore'):
            pij = np.where(fApB >= 0, np.exp(-fApB) / (1 + np.exp(-fApB)), 1 / (1 + np.exp(fApB)))
        pij = np.clip(pij, 1e-7, 1 - 1e-7)
        r = np.zeros((len(Xs), n_classes, n_classes))
        r[:, rows, cols] = pij
        r[:, cols, rows] = 1 - pij
        return _libsvm_coupling(r, n_classes)[:, order]

    if X_check is not None and not np.allclose(fast(X_check), slow(X_check), rtol=0, atol=atol):
        print("fast_rest_proba: mismatch with libsvm, falling back to libsvm (rest_proba).")
        return slow
    return fast

def load_practice(practice_fname, verbose=False):
    ''' Practice epochs saved by buch_cut_and_reorder.py, restricted to the keypresses of full correct 41324 sequences
    ([repo] kp_decoder.py). Returns X, y and the metadata (trial, onset) of the kept keypresses.'''
    epochs = mne.read_epochs(practice_fname, verbose=verbose)
    y = epochs.metadata['key'].to_numpy().astype(int)
    keep = correct_sequence_mask(y, epochs.metadata['trial'].to_numpy())
    return epochs.get_data()[keep].astype(np.float64), y[keep], epochs.metadata.iloc[keep].reset_index(drop=True)

def sequence_index(seq):
    ''' Row of seq in the 1,024 sequences of all_sequences().'''
    return int(np.flatnonzero((all_sequences() == np.array(seq)).all(axis=1))[0])

def sequence_detection_rate(proba):
    ''' Fraction of the typed 41324 detected (p < 0.05 against the 1,024 sequences), from (n_keypresses, 4) cross-validated
    probabilities in typed order.'''
    p_null = null_probabilities(proba.reshape(-1, SEQ_LEN, len(KEYS)))
    pvals = permutation_pvalues(p_null[:, sequence_index(TRAINED_SEQ)], p_null)
    return float(np.mean(pvals < 0.05))

def sequence_rank1_rate(proba):
    ''' Fraction of the typed 41324 that are the most probable of the 1,024 sequences (the 6-20 % of Figure S1B).'''
    p_null = null_probabilities(proba.reshape(-1, SEQ_LEN, len(KEYS)))
    return float(np.mean(p_null.argmax(1) == sequence_index(TRAINED_SEQ)))

def cv_confusion(pipeline, X, y, jobs):
    ''' Cross-validated (n_keypresses, 4) probabilities and confusion matrix, on the shuffled keypresses as in the search,
    the probabilities given back in the original (typed) order.'''
    order = train_order(len(y))
    splits = list(StratifiedKFold(n_splits=5, shuffle=False).split(X[order], y[order]))
    proba = cross_val_predict(pipeline, X[order], y[order], cv=splits, method='predict_proba', n_jobs=jobs)
    proba = proba[:, [list(np.unique(y)).index(k) for k in KEYS]] # predict_proba columns are the sorted classes
    unshuffled = np.empty_like(proba)
    unshuffled[order] = proba
    return unshuffled, confusion_matrix(y, np.array(KEYS)[np.argmax(unshuffled, axis=1)], labels=list(KEYS))

def train_decoder(X, y, grid, n_perm, jobs):
    ''' Grid search under the three criteria, permutation test of each, and selection on the detection rate of the typed
    sequences, not on keypress accuracy ([repo] kp_decoder.py). Returns the chosen decoder as a dict.'''
    order = train_order(len(y))
    Xs, ys = X[order], y[order]
    splits = list(StratifiedKFold(n_splits=5, shuffle=False).split(Xs, ys))
    results = dict()
    for name, scorer in CRITERIA.items():
        t0 = time.time()
        search = GridSearchCV(build_pipeline(), param_grid=build_grid(len(y), grid), cv=splits, n_jobs=jobs,
                              scoring=scorer, refit=True, verbose=0)
        search.fit(Xs, ys)
        # decoders whose cross-validated score is not above chance are discarded
        _, _, pvalue = permutation_test_score(search.best_estimator_, Xs, ys, cv=splits, scoring=scorer,
                                              n_permutations=n_perm, n_jobs=jobs, random_state=RANDOM_STATE)
        print(f"[{name}] score={search.best_score_:.4f}  perm p={pvalue:.4f}  ({time.time() - t0:.0f}s)  {search.best_params_}")
        results[name] = dict(score=float(search.best_score_), pvalue=float(pvalue), params=search.best_params_)

    viable = {name: res for name, res in results.items() if res['pvalue'] < 0.05}
    if not viable:
        return None, results
    for name, res in viable.items():
        res['cv_proba'], res['cv_confusion'] = cv_confusion(build_pipeline().set_params(**res['params']), X, y, jobs)
        res['detection_rate'] = sequence_detection_rate(res['cv_proba'])
        res['rank1_rate'] = sequence_rank1_rate(res['cv_proba'])
        print(f"[{name}] practice sequence detection rate = {res['detection_rate']:.3f}")
    best = max(viable, key=lambda name: viable[name]['detection_rate'])
    chosen = dict(viable[best], name=best)
    chosen['theta'] = detection_threshold(chosen['cv_confusion'])
    print(f"Selected decoder: {best}, theta = {chosen['theta']:.3e} (chance p_seq = {0.25 ** 5:.3e})")
    return chosen, results

# --------------------------------------------------------------------------------------
# Replay detection
# --------------------------------------------------------------------------------------
def decode_windows(fitted, X, bounds, tscl, chunk=4000):
    ''' Decodes every window of 5 x tscl samples lying inside one segment of (n_times, n_channels) data.
    Returns the window end samples (n_windows,) and their key probabilities (n_windows, 5 positions, 4 keys).'''
    mask = valid_window_mask(X.shape[0], bounds, tscl)
    ends, probas = [], []
    buffer_sel, buffer_win, count = [], [], 0

    def flush():
        win = np.concatenate(buffer_win)
        ends.append(np.concatenate(buffer_sel))
        probas.append(rest_proba(fitted, win.reshape(-1, win.shape[2])).reshape(len(win), SEQ_LEN, len(KEYS)))

    # raw windows are read in ~10 MB batches (sliding_resampled's default), whatever their length, and only their 5
    # resampled points are kept until chunk windows are decoded at once, as in [repo] seq_detect.py: a batch of chunk
    # raw windows would take chunk x 5 x tscl x n_channels x 8 bytes, ~4 GB at 2.5 s
    for sel, win in sliding_resampled(X, tscl, valid_starts=mask):
        buffer_sel.append(sel)
        buffer_win.append(win)
        count += len(sel)
        if count >= chunk:
            flush()
            buffer_sel, buffer_win, count = [], [], 0
    if buffer_sel:
        flush()
    if not ends:
        return np.zeros(0, int), np.zeros((0, SEQ_LEN, len(KEYS)))
    return np.concatenate(ends), np.concatenate(probas)

def detect_from_proba(ends, proba, n_times, tscl, theta, original=True):
    ''' Detections of each target from decoded windows: theta gate, permutation p value against the 1,024 sequences,
    Benjamini-Hochberg across the tested windows (what the published pipeline does, [repo] seq_control.py), then
    merging of the detections within one replay duration (authors' rule if original, else the STAR Methods one).
    Returns {target: {'n', 'rate', 'n_tested', 'detections'}}.'''
    out = dict()
    for name, seq in TARGETS.items():
        idx = sequence_index(seq)
        # the sequence probability first, the 1,024-sequence null only where the gate is passed
        p_target = np.prod(proba[:, np.arange(SEQ_LEN), np.array(seq) - 1], axis=1)
        gate = p_target > theta
        pvals = np.ones(n_times)
        if gate.any():
            p_null = null_probabilities(proba[gate])
            pvals[ends[gate]] = permutation_pvalues(p_null[:, idx], p_null)
        tested = pvals < 1.0
        detected = np.zeros(n_times, dtype=bool)
        if tested.any():
            detected[tested] = bh_reject(pvals[tested], FDR_ALPHA)
        merged = merge_detections_original(detected, tscl) if original else dedupe_detections(detected, SEQ_LEN * tscl)
        out[name] = dict(n=int(merged.sum()), rate=replay_rate(int(merged.sum()), n_times),
                         n_tested=int(tested.sum()), detections=np.flatnonzero(merged))
    return out

def detect_replay(fitted, X, bounds, tscl, theta, original=True):
    ''' Detections of each target in (n_times, n_channels) data made of the segments in bounds, at one replay duration.'''
    ends, proba = decode_windows(fitted, X, bounds, tscl)
    return detect_from_proba(ends, proba, X.shape[0], tscl, theta, original)

def per_trial_rates(res, bounds):
    ''' Replay rate of each target in each inter-practice rest, for the correlation with micro-offline gains (Figure 4).'''
    return {name: np.array([replay_rate(int(((res[name]['detections'] >= a) & (res[name]['detections'] < b)).sum()), b - a)
                            for a, b in bounds]) for name in TARGETS}

def load_rest(rest_dir, label, suffix, original=True, verbose=False):
    ''' (n_times, n_channels) rest data and the [start, stop) bounds of its segments, saved by buch_preproc_rest.py.
    The authors' code drops the first 20 s of pre-training rest, used as noise covariance ([repo] do_replay_rest.py).'''
    if label == 'inter':
        data = np.load(rest_dir / f'rest-inter{suffix}.npz')
        return data['X'].astype(np.float64), data['bounds']
    X = mne.io.read_raw_fif(rest_dir / f'rest-{label}{suffix}-raw.fif', verbose=verbose).get_data().T
    if original and label == 'pre':
        X = X[int(PRE_REST_CROP_S * SFREQ):]
    return X, np.array([[0, X.shape[0]]])

# --------------------------------------------------------------------------------------
# Practice ("play") data
# --------------------------------------------------------------------------------------
def concat_segments(segments):
    ''' (n_times, n_channels) data and [start, stop) bounds of a list of (n_i, n_channels) segments.'''
    lengths = np.array([len(seg) for seg in segments])
    ends = np.cumsum(lengths)
    return np.concatenate(segments), np.column_stack([ends - lengths, ends])

def play_segments(training, stacked, stacked_events, practice, test_trials):
    ''' Practice data of the test trials, as (X, bounds) of
      practice  the continuous practice periods (StartPractice -> StopPractice, 10 s each), from the training run;
      stacked   the 200-ms segments around every correctly typed keypress, back to back in typed order, one segment per
                trial, from the stacked recording of buch_cut_and_reorder.py (stacked_events: centre sample, trial, key).
    training and stacked are (n_times, n_channels). A condition without any segment is left out.'''
    cont = [training[int(round(practice[t][0] * SFREQ)): int(round(practice[t][1] * SFREQ))] for t in test_trials
            if practice[t][0] >= 0 and practice[t][1] * SFREQ <= len(training)]
    stack = []
    for t in test_trials:
        centres = stacked_events[stacked_events[:, 1] == t, 0]
        if len(centres):
            stack.append(stacked[centres.min() - PLAY_HALF: centres.max() + PLAY_HALF])
    return {cond: concat_segments(segs) for cond, segs in [('practice', cont), ('stacked', stack)] if segs}

def play_fold_decoders(params, X, y, metadata, practice):
    ''' The decoders were trained on the practice keypresses, so to stay out of sample the practice trials are split into
    N_FOLDS blocks of consecutive trials, each tested with a decoder refitted on the keypresses of the other blocks.
    Returns [(test trials, fitted decoder)].'''
    folds = []
    for test in np.array_split(np.array(sorted(practice)), N_FOLDS):
        train = ~np.isin(metadata['trial'].to_numpy(), test)
        folds.append((test, fit_decoder(params, X[train], y[train])))
    return folds

def play_rates(folds, theta, training, stacked, stacked_events, practice, original=True):
    ''' (n_conditions, n_targets, n_durations) detection rates in the practice data, the counts of every fold summed
    before dividing by the total duration of the condition.'''
    counts = {cond: np.zeros((len(TARGETS), len(TSCLS))) for cond in PLAY_CONDS}
    n_samples = dict.fromkeys(PLAY_CONDS, 0)
    for test, fitted in folds:
        for cond, (Xp, bounds) in play_segments(training, stacked, stacked_events, practice, test).items():
            n_samples[cond] += len(Xp)
            for k, tscl in enumerate(TSCLS):
                res = detect_replay(fitted, Xp, bounds, tscl, theta, original)
                counts[cond][:, k] += [res[name]['n'] for name in TARGETS]
    return np.stack([counts[cond] * SFREQ / max(n_samples[cond], 1) for cond in PLAY_CONDS])

def load_play(raw_dir, suffix, verbose=False):
    ''' Training run (n_times, n_channels), stacked recording (n_times, n_channels) and its events, saved by
    buch_cut_and_reorder.py.'''
    training = mne.io.read_raw_fif(raw_dir / f'training{suffix}-raw.fif', verbose=verbose).get_data().T
    stacked = mne.io.read_raw_fif(raw_dir / f'stacked{suffix}-raw.fif', verbose=verbose).get_data().T
    stacked_events = np.load(raw_dir / f'stacked{suffix}-events.npy', allow_pickle=False)
    return training, stacked, stacked_events
