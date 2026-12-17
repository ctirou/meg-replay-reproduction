"""Dummy-decoder null of the replay rates (Buch et al. 2021): decoders trained on shuffled key labels.

If a replay rate comes from how the data are processed rather than from what the decoder knows about the keys, a decoder
that knows nothing about them should show it too. Each dummy permutes the key labels of the practice keypresses (class
proportions kept), with the hyper-parameters buch_replay.py selected. Its theta comes from its own cross-validated
confusion matrix, as in the pipeline, and replay is detected in every rest period and in the practice data (as in
buch_play.py, out of sample over blocks of trials) at every duration. This generalises the single shuffle of
data_buch/replay_rest_controls_shuffled_Buch.py to a distribution.

The dummies are fitted first, in parallel over the SLURM CPUs. The windows of each data unit (rest period, practice
fold and condition) at each duration don't depend on the decoder, so they are resampled once and decoded by every dummy,
one parallel task per (unit, duration); the decoding of the windows still scales with N_PERMS_DUMMY. The SVM is evaluated
with matrix products (fast_rest_proba), checked against libsvm for every dummy.

Saved, as {'rates', 'balanced_accuracy', 'theta', ...} with rates (n_dummy, rest or condition, target, duration):
  BUCH_DERIV / replay / subject / data / dummy-rest{suffix}.pkl
  BUCH_DERIV / play / data / {subject}_play{suffix}_dummy.pkl

    python buch_stats_dummy.py
"""
import os
import sys
import gc
import pickle
import numpy as np
import os.path as op
from functools import partial
from joblib import Parallel, delayed

from buch_base import KEYS, SEQ_LEN, SFREQ, detection_threshold, sliding_resampled, valid_window_mask
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, PLAY_CONDS, REST_LABELS, TARGETS, TSCLS, build_pipeline,
                               cv_confusion, detect_from_proba, fast_rest_proba, fit_decoder, load_events, load_play,
                               load_practice, load_rest, play_fold_decoders, play_segments, rest_proba, trial_bounds)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
overwrite = True
N_PERMS_DUMMY = 96 # a multiple of the SLURM CPUs (32), so the dummy fits run in full waves
process_play = True # also the null of the practice data (buch_play.py)

suffix = '_zca' # as in buch_replay.py
original = True
random_state = 42
jobs = -1

# test
subject = subjects[1]

def fit_dummy(seed, params, X, y, metadata, practice, with_play):
    ''' One dummy decoder: shuffle the key labels and fit the decoder, plus the per-fold decoders of the practice data.
    Returns (fitted, [(test trials, fitted fold decoder)] or None, balanced accuracy, theta).'''
    y_shuf = np.random.default_rng(seed).permutation(y)
    # theta from the dummy's own cross-validated confusion matrix
    _, cm = cv_confusion(build_pipeline().set_params(**params), X, y_shuf, 1)
    balanced_accuracy = float(np.mean(np.diag(cm) / np.maximum(cm.sum(1), 1)))
    theta = detection_threshold(cm)
    fitted = fit_decoder(params, X, y_shuf)
    folds = play_fold_decoders(params, X, y_shuf, metadata, practice) if with_play else None
    return fitted, folds, balanced_accuracy, theta

def resampled_windows(X, bounds, tscl):
    ''' Every window of 5 x tscl samples inside one segment of (n_times, n_channels) data, compressed to 5 points as in
    decode_windows. Returns the window end samples (n_windows,) and the windows (n_windows, 5, n_channels).'''
    pieces = list(sliding_resampled(X, tscl, valid_starts=valid_window_mask(X.shape[0], bounds, tscl)))
    if not pieces:
        return np.zeros(0, int), np.zeros((0, SEQ_LEN, X.shape[1]))
    return np.concatenate([sel for sel, _ in pieces]), np.concatenate([win for _, win in pieces])

def score_unit(decoders, thetas, X, bounds, tscl, chunk=2000, fast=True):
    ''' The windows of one data unit at one duration are resampled once and decoded by every dummy (they don't depend on
    the decoder), which gives the same detections as detect_replay per dummy. With fast, the windows are decoded by
    fast_rest_proba (BLAS kernel), checked against libsvm on the first windows of each dummy.
    Returns the detection counts (n_dummy, n_targets).'''
    ends, windows = resampled_windows(X, bounds, tscl)
    counts = np.zeros((len(decoders), len(TARGETS)))
    X_check = windows[:20].reshape(-1, windows.shape[2])
    for d, (fitted, theta) in enumerate(zip(decoders, thetas)):
        predict = fast_rest_proba(fitted, X_check) if fast and len(windows) else partial(rest_proba, fitted)
        proba = np.zeros((len(windows), SEQ_LEN, len(KEYS)))
        # chunks bound the memory of the scaled windows and of the (5 x chunk, n_support_vectors) kernel
        for c0 in range(0, len(windows), chunk):
            win = windows[c0:c0 + chunk]
            proba[c0:c0 + chunk] = predict(win.reshape(-1, win.shape[2])).reshape(len(win), SEQ_LEN, len(KEYS))
        res = detect_from_proba(ends, proba, X.shape[0], tscl, theta, original)
        counts[d] = [res[name]['n'] for name in TARGETS]
    return counts

def save_raw(fname, rates, balanced_accuracy, theta, labels):
    ''' Saves the rates of every dummy, (n_dummy, n_labels, n_targets, n_durations), float32 to keep files small.'''
    with open(fname, 'wb') as f:
        pickle.dump(dict(rates=np.array(rates, dtype=np.float32), balanced_accuracy=np.array(balanced_accuracy),
                         theta=np.array(theta), labels=np.array(labels), targets=np.array(list(TARGETS)),
                         tscls=np.array(TSCLS)), f)

def shuffle_subject(subject, jobs, verbose):

    # per-subject generator, so null draws don't depend on which subjects ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    raw_dir = BUCH_DERIV / 'preprocessed' / subject
    out_dir = ensured(BUCH_DERIV / 'replay' / subject / 'data')
    play_dir = ensured(BUCH_DERIV / 'play' / 'data')
    replay_fname = out_dir / f'replay{suffix}.npz'

    fname = out_dir / f'dummy-rest{suffix}.pkl'
    play_fname = play_dir / f'{subject}_play{suffix}_dummy.pkl'
    if op.exists(fname) and (op.exists(play_fname) or not process_play) and not overwrite:
        print(f"Dummy decoders for {subject} already processed.")
        return
    if not op.exists(replay_fname):
        print(f"{subject}: {replay_fname.name} not found (no decoder), skipped.")
        return

    params = np.load(replay_fname, allow_pickle=True)['params'].item()
    X, y, metadata = load_practice(raw_dir / f'practice{suffix}-epo.fif', verbose)

    # rest and practice data are loaded once and reused for every dummy
    rests = [load_rest(raw_dir, label, suffix, original, verbose) for label in REST_LABELS]
    play = load_play(raw_dir, suffix, verbose) if process_play else None
    practice = trial_bounds(load_events(subject), 'StartPractice', 'StopPractice')

    # 1. dummies are fitted in parallel; each gets its own seed drawn from the subject generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_PERMS_DUMMY)
    print(f"{subject}: fitting {N_PERMS_DUMMY} dummy decoders...")
    fits = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(fit_dummy)(seed, params, X, y, metadata, practice, play is not None) for seed in seeds)
    decoders, folds, balanced_accuracy, theta = zip(*fits)
    del fits
    print(f"{subject}: dummy balanced accuracy {np.mean(balanced_accuracy):.3f} (chance 0.25)")

    # 2. one task per (data unit, duration): its windows are resampled once and decoded by every dummy
    tasks, keys = [], []
    for i, (Xrest, bounds) in enumerate(rests):
        for k, tscl in enumerate(TSCLS):
            tasks.append(delayed(score_unit)(decoders, theta, Xrest, bounds, tscl))
            keys.append(('rest', i, k))
    n_samples = dict.fromkeys(PLAY_CONDS, 0)
    if play is not None:
        # the test trials of each fold are the same for every dummy (play_fold_decoders splits the trials, not the labels)
        for f, (test, _) in enumerate(folds[0]):
            fold_decoders = [dummy_folds[f][1] for dummy_folds in folds]
            for cond, (Xp, bounds) in play_segments(*play, practice, test).items():
                n_samples[cond] += len(Xp)
                for k, tscl in enumerate(TSCLS):
                    tasks.append(delayed(score_unit)(fold_decoders, theta, Xp, bounds, tscl))
                    keys.append(('play', PLAY_CONDS.index(cond), k))
    print(f"{subject}: decoding {len(tasks)} (data, duration) units with every dummy...")
    counts = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(tasks)

    # (n_dummy, rest or condition, target, duration), as rest rates = replay_rate(n, n_times) and play_rates
    rest_counts = np.zeros((N_PERMS_DUMMY, len(rests), len(TARGETS), len(TSCLS)))
    play_counts = np.zeros((N_PERMS_DUMMY, len(PLAY_CONDS), len(TARGETS), len(TSCLS)))
    for (kind, i, k), c in zip(keys, counts):
        if kind == 'rest':
            rest_counts[:, i, :, k] = c
        else:
            play_counts[:, i, :, k] += c # fold counts summed before dividing by the condition's total duration
    rest_dummy = rest_counts * SFREQ / np.array([len(Xrest) for Xrest, _ in rests])[None, :, None, None]
    play_dummy = play_counts * SFREQ / np.array([max(n_samples[cond], 1) for cond in PLAY_CONDS])[None, :, None, None]
    del counts, decoders, folds

    save_raw(fname, rest_dummy, balanced_accuracy, theta, REST_LABELS)
    if process_play:
        save_raw(play_fname, play_dummy, balanced_accuracy, theta, PLAY_CONDS)

    del X, rests, play
    gc.collect()

if is_cluster:
    # Check that SLURM_ARRAY_TASK_ID is available and use it to get the subject
    try:
        subject_num = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        subject = subjects[subject_num]
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        shuffle_subject(subject, jobs, verbose)
    except (IndexError, ValueError) as e:
        print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
        sys.exit(1)
else:
    jobs = -1
    for subject in subjects:
        shuffle_subject(subject, jobs, verbose)
