"""Circular-shift null of the sequenceness, for every participant.

Each state's decoded probability time course is circularly shifted by its own random offset,
and sequenceness is recomputed with the true transition matrix. That preserves every state's
autocorrelation and marginal, and destroys only the temporal alignment between states, which
is the null "states reactivate, but not in sequence".

It reads the probabilities saved by 02_classifier_training.py (rest) and 02b_reordering.py
(reordered localizer), so no classifier is refitted. Each shifted curve is saved with the real
transition matrix only (nothing is de-biased), next to the real sequenceness, and the
95th percentile is taken at plotting time.

The reordered localizer gets one null per analysis of 03_replay.py: 'concat' shifts the
concatenated folds, 'avg' shifts each fold on its own and averages the per-fold curves.

Locally: python 04b_null_circular_shift.py (all participants, or those of TDLM_SUBJS)
Cluster: sbatch liu/slurm/04b_null_circular_shift.sbatch (one SLURM array task per participant)
"""
import gc
import os
import os.path as op
import sys

import numpy as np
from joblib import Parallel, delayed

from config import (load_params, participants, reordered_transitions, rest_periods, rest_transitions,
                    run_participants, run_reordered)
from replay_common.stats import save_null
from replay_common.tdlm import circular_shift, compute_1step_alpha

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

# parameters and stats folder of the analysis (PARAMS, see config.py), the same as the real curves
P, path_stats, path_outputs = load_params()

verbose = True
overwrite = True
N_SHIFT = 1000

# TDLM settings, the same for the real curves (03_replay.py) and both nulls, the reordered localizer with
# reordered_alpha_freq instead of alpha_freq;
# the nulls use the real transition matrix only (no state shuffles), as nothing is de-biased
max_lag = P['max_lag']
alpha_freq = P['alpha_freq']
reordered_alpha_freq = P['reordered_alpha_freq']
max_true_trans = P['max_true_trans']

random_state = 42 # Try others ? 
# rest recordings, in the order of their first analysis in rest_periods
recordings = list(dict.fromkeys(recording for analyses in rest_periods.values() for recording in analyses.values()))


def sequenceness(probas, tf, alpha_freq):
    ''' (fwd, bkw) sequenceness of (n_times, n_states) probas with the real transition matrix, each of shape (max_lag + 1,).
    alpha_freq is alpha_freq for the rest and reordered_alpha_freq for the reordered localizer.'''
    # n_shuf=0: only the real transition matrix (row 0), the state shuffles are not needed without de-biasing
    fwd, bkw = compute_1step_alpha(probas, tf, n_shuf=0, max_lag=max_lag,
                                   alpha_period=alpha_freq, max_true_trans=max_true_trans, rng=random_state)
    return np.asarray(fwd)[0], np.asarray(bkw)[0]

def run_shift(seed, rests, rest_tfs, tf, play, fold_lengths):
    ''' One circular shift: new offsets for every rest recording and the play data, then sequenceness of each.

    Returns (rest curves, play 'concat', play 'avg'), the play curves None without play data. Each rest recording is
    shifted once, and each rest period is the mean of its analyses, as in 03_replay.py. For 'avg' each fold is
    shifted on its own, analysed separately, and the per-fold curves are averaged, as the real 'avg' curve.'''
    rng = np.random.default_rng(seed)
    shifted = {recording: circular_shift(rests[recording], rng) for recording in recordings}
    rest_curves = []
    for analyses in rest_periods.values():
        per_analysis = [sequenceness(shifted[recording], rest_tfs[analysis], alpha_freq)
                        for analysis, recording in analyses.items()]
        rest_curves.append((np.mean([fwd for fwd, _ in per_analysis], axis=0),
                            np.mean([bkw for _, bkw in per_analysis], axis=0)))
    if play is None:
        return rest_curves, None, None
    play_concat = sequenceness(circular_shift(play, rng), tf, reordered_alpha_freq)
    per_fold = [sequenceness(circular_shift(fold, rng), tf, reordered_alpha_freq)
                for fold in np.split(play, np.cumsum(fold_lengths)[:-1])]
    play_avg = np.mean([fwd for fwd, _ in per_fold], axis=0), np.mean([bkw for _, bkw in per_fold], axis=0)
    return rest_curves, play_concat, play_avg

def shift_participant(participant, jobs, verbose):

    # per-participant generator, so null draws don't depend on which participants ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(participant[-2:])])

    # saved next to the real sequenceness, read by the figures
    fnames = [path_stats / f'{participant}_shift-rest-{period}.pkl' for period in rest_periods]
    play_fnames = [path_stats / f'{participant}_play_shift_concat.pkl', path_stats / f'{participant}_play_shift_avg.pkl']
    if not run_reordered:
        play_fnames = []
    if all(op.exists(fname) for fname in fnames + play_fnames) and not overwrite:
        print(f"Circular shifts for {participant} already processed.")
        return

    # decoded probabilities saved by 02_classifier_training.py, (n_times, n_states), of every rest recording
    rests = {}
    for recording in recordings:
        with np.load(path_stats / f'{participant}_probas_{recording}.npz') as data:
            rests[recording] = data['probas']
    # probabilities saved by 02b_reordering.py, (n_times, n_states), on all folds of the reordered localizer,
    # and the number of samples of each fold, with run_reordered
    play, fold_lengths = None, None
    if run_reordered:
        with np.load(path_stats / f'{participant}_probas_reordered.npz') as data:
            play, fold_lengths = data['probas'], data['fold_lengths']

    # shifts run in parallel; each gets its own seed drawn from the participant generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_SHIFT)
    print(f"{participant} : {N_SHIFT} circular shifts...")
    results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(run_shift)(seed, rests, rest_transitions(participant),
                           reordered_transitions(participant) if run_reordered else None, play, fold_lengths)
        for seed in seeds)

    # {'fwd', 'bkw'}, each of shape (n_shift, max_lag + 1): rest periods, then play concat and avg
    for i, fname in enumerate(fnames):
        save_null(fname, [res[0][i] for res in results])
    for i, fname in enumerate(play_fnames):
        save_null(fname, [res[1 + i] for res in results])

    del results, rests, play
    gc.collect()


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
        shift_participant(participant, jobs, verbose)
    else:
        for participant in run_participants:
            shift_participant(participant, -1, verbose)
