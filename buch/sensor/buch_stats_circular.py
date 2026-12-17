"""Circular-shift null of the replay rates (Buch et al. 2021), for every subject.

The decoder of buch_replay.py gives, for every window, a (5 positions, 4 keys) probability matrix. Here the probabilities
of each key are circularly shifted over the windows by their own random offset (the same for its 5 positions), then
renormalised over keys, and detection is rerun with the real theta. That keeps every key's autocorrelation and marginal
and destroys only the alignment between keys, which is the null "keys reactivate, but not in sequence". Renormalising
leaves the ranking among the 1,024 sequences unchanged and keeps the theta gate on probabilities.

The decoders are refitted from the settings buch_replay.py saved (deterministic), and every rest period and practice
fold (as in buch_play.py) is decoded once per duration; only the detection is repeated for every shift. Durations are
processed one at a time to keep the decoded windows of a single duration in memory.

Saved, as {'rates', ...} with rates (n_shift, rest or condition, target, duration):
  BUCH_DERIV / replay / subject / data / shift-rest{suffix}.pkl
  BUCH_DERIV / play / data / {subject}_play{suffix}_shift.pkl

    python buch_stats_circular.py
"""
import os
import sys
import gc
import pickle
import numpy as np
import os.path as op
from joblib import Parallel, delayed

from buch_base import SFREQ
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, PLAY_CONDS, REST_LABELS, TARGETS, TSCLS, decode_windows,
                               detect_from_proba, fit_decoder, load_events, load_play, load_practice, load_rest,
                               play_fold_decoders, play_segments, trial_bounds, tscl_to_ms)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
overwrite = True
N_SHIFT = 1000
process_play = True # also the null of the practice data (buch_play.py)

suffix = '_zca' # as in buch_replay.py
original = True
random_state = 42
jobs = -1

# test
subject = subjects[1]

def circular_shift(proba, rng):
    ''' Circularly shifts the (n_windows, 5, 4) probabilities of each key by its own random offset over the windows,
    then renormalises them over keys.'''
    n_windows = len(proba)
    shifted = np.stack([np.roll(proba[:, :, k], int(rng.integers(n_windows)), axis=0) for k in range(proba.shape[2])], axis=2)
    return shifted / shifted.sum(axis=2, keepdims=True)

def run_shift(seed, units, tscl, theta):
    ''' One circular shift of every decoded unit (rest period or practice fold) at one duration.
    Returns the (n_units, n_targets) detection counts.'''
    rng = np.random.default_rng([seed, tscl])
    counts = np.zeros((len(units), len(TARGETS)))
    for u, (ends, proba, n_times) in enumerate(units):
        res = detect_from_proba(ends, circular_shift(proba, rng), n_times, tscl, theta, original)
        counts[u] = [res[name]['n'] for name in TARGETS]
    return counts

def save_raw(fname, rates, labels):
    ''' Saves the rates of every shift, (n_shift, n_labels, n_targets, n_durations), float32 to keep files small.'''
    with open(fname, 'wb') as f:
        pickle.dump(dict(rates=np.array(rates, dtype=np.float32), labels=np.array(labels),
                         targets=np.array(list(TARGETS)), tscls=np.array(TSCLS)), f)

def shift_subject(subject, jobs, verbose):

    # per-subject generator, so null draws don't depend on which subjects ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    raw_dir = BUCH_DERIV / 'preprocessed' / subject
    out_dir = ensured(BUCH_DERIV / 'replay' / subject / 'data')
    play_dir = ensured(BUCH_DERIV / 'play' / 'data')
    replay_fname = out_dir / f'replay{suffix}.npz'

    fname = out_dir / f'shift-rest{suffix}.pkl'
    play_fname = play_dir / f'{subject}_play{suffix}_shift.pkl'
    if op.exists(fname) and (op.exists(play_fname) or not process_play) and not overwrite:
        print(f"Circular shifts for {subject} already processed.")
        return
    if not op.exists(replay_fname):
        print(f"{subject}: {replay_fname.name} not found (no decoder), skipped.")
        return

    saved = np.load(replay_fname, allow_pickle=True)
    params, theta = saved['params'].item(), float(saved['theta'])
    X, y, metadata = load_practice(raw_dir / f'practice{suffix}-epo.fif', verbose)
    fitted = fit_decoder(params, X, y)

    # units: (label, decoder, X, bounds); the practice folds of a condition are summed into one rate, as in buch_play.py
    units = [(label, fitted) + load_rest(raw_dir, label, suffix, original, verbose) for label in REST_LABELS]
    if process_play:
        training, stacked, stacked_events = load_play(raw_dir, suffix, verbose)
        practice = trial_bounds(load_events(subject), 'StartPractice', 'StopPractice')
        for test, fitted_fold in play_fold_decoders(params, X, y, metadata, practice):
            units += [(cond, fitted_fold, Xp, bounds) for cond, (Xp, bounds) in
                      play_segments(training, stacked, stacked_events, practice, test).items()]
        del training, stacked
    del X
    gc.collect()
    labels = np.array([unit[0] for unit in units])
    n_times = np.array([len(unit[2]) for unit in units])

    # shifts run in parallel; each gets its own seed drawn from the subject generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_SHIFT)
    counts = np.zeros((N_SHIFT, len(units), len(TARGETS), len(TSCLS)))
    for k, tscl in enumerate(TSCLS):
        print(f"{subject}: {N_SHIFT} circular shifts at {tscl_to_ms(tscl):.0f} ms...")
        decoded = [decode_windows(dec, Xu, bounds, tscl) + (len(Xu),) for _, dec, Xu, bounds in units]
        results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
            delayed(run_shift)(seed, decoded, tscl, theta) for seed in seeds)
        counts[:, :, :, k] = np.array(results)
        del decoded, results
        gc.collect()

    # detections per second of each rest period / practice condition, folds summed: (n_shift, n_labels, n_targets, n_durations)
    def rates_of(names):
        return np.stack([counts[:, labels == name].sum(1) * SFREQ / n_times[labels == name].sum() for name in names], axis=1)
    save_raw(fname, rates_of(REST_LABELS), REST_LABELS)
    if process_play:
        save_raw(play_fname, rates_of(PLAY_CONDS), PLAY_CONDS)

    del units, counts
    gc.collect()

if is_cluster:
    # Check that SLURM_ARRAY_TASK_ID is available and use it to get the subject
    try:
        subject_num = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        subject = subjects[subject_num]
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        shift_subject(subject, jobs, verbose)
    except (IndexError, ValueError) as e:
        print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
        sys.exit(1)
else:
    jobs = -1
    for subject in subjects:
        shift_subject(subject, jobs, verbose)
