"""Dummy-classifier null: the classifiers are refitted on shuffled stimulus labels and applied to the same data as
the real ones, N_PERMS_DUMMY times per participant.
- rest: trained on the samples saved by 02_classifier_training.py (<participant>_rest_train.npz), applied to the rest
  recordings, cropped and cleaned as in 02_classifier_training.py; each rest period is the mean of its analyses
  (rest_periods of config.py), as in 03_replay.py
- reordered localizer: refitted in every fold on the samples saved by 02b_reordering.py (<participant>_play_folds.npz)
Each null curve is saved with the real transition matrix only (nothing is de-biased), next to the real sequenceness.

Locally: python 04a_null_dummy_clf.py (all participants, or those of TDLM_SUBJS)
Cluster: sbatch liu/slurm/04a_null_dummy_clf.sbatch (one SLURM array task per participant)
"""
import gc
import os
import os.path as op
import sys

import mne
import numpy as np
from joblib import Parallel, delayed

from config import (ch_type, load_params, participants, path_preprocessed, reordered_transitions, rest_periods,
                    rest_recordings, rest_transitions, run_participants, run_reordered)
from replay_common.preprocessing import bad_mask
from replay_common.stats import save_null
from replay_common.tdlm import compute_1step_alpha
from utils import (crop_rest, predict_probas, read_events, rest_bad_segments, rest_mad, scale_samples,
                   train_ovr_classifiers)

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

# parameters and stats folder of the analysis (PARAMS, see config.py), the same as the real curves
P, path_stats, path_outputs = load_params()

verbose = True
overwrite = True
N_PERMS_DUMMY = 1000
# which dummies to compute: on rest (classifiers of 02_classifier_training.py) and on the reordered
# localizer (classifiers of 02b_reordering.py, refitted on every fold), with run_reordered
RUN_REST = True
RUN_PLAY = run_reordered

# TDLM settings, the same for the real curves (03_replay.py) and both nulls, the reordered localizer with
# reordered_alpha_freq instead of alpha_freq;
# the nulls use the real transition matrix only (no state shuffles), as nothing is de-biased
max_lag = P['max_lag']
alpha_freq = P['alpha_freq']
reordered_alpha_freq = P['reordered_alpha_freq']
max_true_trans = P['max_true_trans']

random_state = 42 # Try others ? 


def tdlm_1step(probas, tf, alpha_freq):
    ''' (fwd, bkw) of (n_times, n_states) probas with the real transition matrix, each of shape (max_lag + 1,).
    alpha_freq is alpha_freq for the rest and reordered_alpha_freq for the reordered localizer.'''
    # n_shuf=0: only the real transition matrix (row 0), the state shuffles are not needed without de-biasing
    fwd, bkw = compute_1step_alpha(probas, tf, n_shuf=0, max_lag=max_lag,
                                   alpha_period=alpha_freq, max_true_trans=max_true_trans, rng=random_state)
    return np.asarray(fwd)[0], np.asarray(bkw)[0]

def run_dummy(seed, X_specific, y_specific, X_fixation, rest_tfs, rests):
    ''' One dummy classifier: shuffle the stimulus labels, fit, and decode every rest recording, its samples in bad
    segments handled as in 02_classifier_training.py (P['bad_segments']). Returns the (fwd, bkw) of every rest
    period, the mean of its analyses.'''
    y_shuffled = np.random.default_rng(seed).permutation(y_specific)
    # one classifier per state, fitted on the shuffled labels; reused for every rest recording below
    classifiers = train_ovr_classifiers(X_specific, y_shuffled, X_fixation, P)
    probas = {recording: rest_bad_segments(predict_probas(classifiers, rest.T), bad, P)
              for recording, (rest, bad) in rests.items()}
    curves = []
    for analyses in rest_periods.values():
        per_analysis = [tdlm_1step(probas[recording], rest_tfs[analysis], alpha_freq)
                        for analysis, recording in analyses.items()]
        curves.append((np.mean([fwd for fwd, _ in per_analysis], axis=0),
                       np.mean([bkw for _, bkw in per_analysis], axis=0)))
    return curves

def run_play_dummy(seed, folds, tf):
    ''' One dummy classifier on the reordered localizer: in every fold, shuffle the training labels, fit, and decode the held-out reordered data.

    Returns the (fwd, bkw) of both analyses of 03_replay.py: 'concat' (folds concatenated,
    then TDLM once) and 'avg' (TDLM on each fold, then averaged).'''
    rng = np.random.default_rng(seed)
    probas = []
    for X_specific, y_specific, X_fixation, X_reord in folds:
        classifiers = train_ovr_classifiers(X_specific, rng.permutation(y_specific), X_fixation, P)
        probas.append(predict_probas(classifiers, X_reord))
    concat = tdlm_1step(np.concatenate(probas, axis=0), tf, reordered_alpha_freq)
    per_fold = [tdlm_1step(proba, tf, reordered_alpha_freq) for proba in probas]
    avg = np.mean([fwd for fwd, _ in per_fold], axis=0), np.mean([bkw for _, bkw in per_fold], axis=0)
    return concat, avg

def load_rest(participant, recording, ch_names, verbose):
    ''' Rest data (n_channels, n_times) from the trigger to 5 min after, as in 02_classifier_training.py, and its
    samples in bad segments (n_times,).'''
    fname = path_preprocessed / f'{participant}_preprocessed_{recording}_raw.fif'
    raw = mne.io.read_raw_fif(fname, preload=True, verbose=verbose)
    events = read_events(raw, path_preprocessed / f'{participant}_{recording}-eve.fif')
    raw = crop_rest(raw, events, rest_recordings[recording])
    bad = bad_mask(raw)
    raw.pick(picks=ch_type, exclude='bads')
    # the classifiers are applied channel by channel, so rest must have the training channels in the same order
    assert raw.ch_names == ch_names, f'{fname.name}: channels differ from the localizer'
    # MAD artifacts set to 0 (P['rest_mad']), then scaled with P['scaler'] = 'scalefunc', as in 02_classifier_training.py
    return scale_samples(rest_mad(raw.get_data(), P, fname.name), P), bad

def shuffle_rest(participant, jobs, verbose):

    # per-participant generator, so null draws don't depend on which participants ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(participant[-2:])])

    fnames = {period: path_stats / f'{participant}_dummy-rest-{period}.pkl' for period in rest_periods}
    if all(op.exists(fname) for fname in fnames.values()) and not overwrite:
        print(f"Dummy classifiers for {participant} already processed.")
        return

    # training samples saved by 02_classifier_training.py: stimulus samples at its decoding time, null samples at
    # tfix, so the dummies are trained on exactly the same data as the real classifiers
    with np.load(path_stats / f'{participant}_rest_train.npz') as data:
        X_specific, y_specific, X_fixation = data['X_specific'], data['y_specific'], data['X_fixation']
        ch_names = list(data['ch_names'])
        print(f'{participant}: decoding time {float(data["tpeak"])*1000:.0f} ms')
    print(f'Null data shape: {X_fixation.shape}')

    # rest data are loaded once and reused for every shuffle
    recordings = dict.fromkeys(recording for analyses in rest_periods.values() for recording in analyses.values())
    rests = {recording: load_rest(participant, recording, ch_names, verbose) for recording in recordings}
    rest_tfs = rest_transitions(participant)

    # dummies run in parallel; each gets its own seed drawn from the participant generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_PERMS_DUMMY)
    print(f"{participant} : {N_PERMS_DUMMY} dummy classifiers...")
    results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(run_dummy)(seed, X_specific, y_specific, X_fixation, rest_tfs, rests)
        for seed in seeds)

    # {'fwd', 'bkw'}, each of shape (n_dummy, max_lag + 1)
    for i, fname in enumerate(fnames.values()):
        save_null(fname, [res[i] for res in results])

    del results, X_specific, X_fixation, rests
    gc.collect()

def shuffle_play(participant, jobs, verbose):

    # per-participant generator, separate from the rest dummies' so that turning RUN_REST on or off does not change these draws
    rng = np.random.default_rng(seed=[random_state, int(participant[-2:]), 1])

    fnames = [path_stats / f'{participant}_play_dummy_concat.pkl', path_stats / f'{participant}_play_dummy_avg.pkl']
    if all(op.exists(fname) for fname in fnames) and not overwrite:
        print(f"Play dummy classifiers for {participant} already processed.")
        return

    # training samples and reordered held-out data of every fold, saved by 02b_reordering.py,
    # so the dummies are trained and tested on exactly the same data as the real classifiers
    with np.load(path_stats / f'{participant}_play_folds.npz') as data:
        folds = [tuple(data[f'{key}_{fold}'] for key in ('X_specific', 'y_specific', 'X_fixation', 'X_reord'))
                 for fold in range(int(data['n_folds']))]

    # dummies run in parallel; each gets its own seed drawn from the participant generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_PERMS_DUMMY)
    print(f"{participant} : {N_PERMS_DUMMY} dummy classifiers on the reordered localizer ({len(folds)} folds)...")
    results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(run_play_dummy)(seed, folds, reordered_transitions(participant))
        for seed in seeds)

    # {'fwd', 'bkw'}, each of shape (n_dummy, max_lag + 1): concat, then avg
    for fname, curves in zip(fnames, zip(*results)):
        save_null(fname, curves)

    del results, folds
    gc.collect()

def run_participant(participant, jobs, verbose):
    if RUN_REST:
        shuffle_rest(participant, jobs, verbose)
    if RUN_PLAY:
        shuffle_play(participant, jobs, verbose)


if __name__ == '__main__':
    if is_cluster:
        # the SLURM array index is a position in participants (config.py)
        try:
            participant = participants[int(os.getenv("SLURM_ARRAY_TASK_ID"))]
            jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        except (IndexError, ValueError, TypeError):
            print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
            sys.exit(1)
        # outside the try, so errors raised during the analysis are not reported as a bad task ID
        run_participant(participant, jobs, verbose)
    else:
        for participant in run_participants:
            run_participant(participant, -1, verbose)
