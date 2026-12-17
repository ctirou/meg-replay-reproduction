"""Circular-shift null of the rest sequenceness, for every participant.

Each state's decoded probability time course is circularly shifted by its own random offset,
and sequenceness is recomputed with the true transition matrix. That preserves every state's
autocorrelation and marginal, and destroys only the temporal alignment between states, which
is the null "states reactivate, but not in sequence".

It reads the probabilities saved by replay.py and play.py, so no classifier is refitted. Each
shifted curve is saved with the real transition matrix only (nothing is de-biased), and the
95th percentile is taken at plotting time.
"""
import os
import sys
import numpy as np
import gc
from joblib import Parallel, delayed
import os.path as op

from config import BIDS, SESS, SUBJS
from parameter_sweep.params import alpha_from_npz
from replay_common.stats import save_null
from replay_common.tdlm import circular_shift, compute_1step_alpha
from replay_common.utils import ensured
from utils import n_breaks_used

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True
overwrite = True
N_SHIFT = 1000
process_individual = False # also the old null of the individual breaks, averaged over breaks (shift-rest-inter files); needs replay.py run with process_individual

random_state = 42
jobs = -1
seq_train = False # True for the classifiers trained on sequence blocks (replay.py and play.py with seq_train = True)
session = sessions[0] # use first session only for now

# test
subject = subjects[1]

def sequenceness(probas, tf, max_lag, alpha_freq):
    ''' (fwd, bkw) sequenceness of (n_times, n_states) probas with the real transition matrix, each of shape (max_lag + 1,).'''
    # n_shuf=0: only the real transition matrix (row 0), the state shuffles are not needed without de-biasing
    # fwd, bkw = tdlm.compute_1step(probas, tf, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=0)
    fwd, bkw = compute_1step_alpha(probas, tf, alpha_period=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=0)
    return np.asarray(fwd)[0], np.asarray(bkw)[0]

def run_shift(seed, rests, tf, max_lag, alpha_freqs, play, play_tf, play_max_lag, play_alpha_freq, breaks=None, breaks_alpha_freq=None):
    ''' One circular shift: new offsets for every rest segment and the play data, then sequenceness of each.
    alpha_freqs: alpha period in samples of every rest segment (None for no alpha control), in the order of rests.
    breaks: if given, (n_breaks, n_times, n_states) individual breaks, each shifted on its own, sequenceness averaged over breaks.'''
    rng = np.random.default_rng(seed)
    out = ([sequenceness(circular_shift(rest, rng), tf, max_lag, alpha_freq) for rest, alpha_freq in zip(rests, alpha_freqs)],
           sequenceness(circular_shift(play, rng), play_tf, play_max_lag, play_alpha_freq))
    individual = None
    if breaks is not None:
        each = [sequenceness(circular_shift(rest, rng), tf, max_lag, breaks_alpha_freq) for rest in breaks]
        individual = tuple(np.nanmean([x[k] for x in each], axis=0) for k in range(2))
    return out + (individual,)

def shift_subject(subject, jobs, verbose):

    # per-subject generator, so null draws don't depend on which subjects ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / ('replay' if not seq_train else 'replay_seq_trained') / subject / 'data')
    play_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / ('play' if not seq_train else 'play_seq_trained') / 'data')

    has_rest = not (subject == 'sub-02' and session == '01') # no resting data for sub-02 session 01
    fnames = [f'shift-cont-rest-inter-{session}.pkl'] + ([f'shift-rest-pre-{session}.pkl', f'shift-rest-post-{session}.pkl'] if has_rest else []) \
        + ([f'shift-rest-inter-{session}.pkl'] if process_individual else [])
    play_fname = play_dir / f'{subject}-{session}_play_shift.pkl'
    if all(op.exists(out_dir / fname) for fname in fnames) and op.exists(play_fname) and not overwrite:
        print(f"Circular shifts for {subject} session {session} already processed.")
        return

    # decoded probabilities saved by replay.py, each (n_times, n_states): pre, post, and the sequence breaks concatenated in time
    periods = (['pre', 'post'] if has_rest else []) + ['inter']
    probas = {period: np.load(out_dir / (f'cont-rest-seq-{session}-probas.npz' if period == 'inter' else f'rest-{period}-{session}-probas.npz'))
              for period in periods}
    tf, max_lag = probas['inter']['tf'], int(probas['inter']['max_lag'])
    rests = [probas[period]['probas'] for period in periods]
    # alpha period of every period as used by replay.py (None: no alpha control)
    alpha_freqs = [alpha_from_npz(probas[period]['alpha_freq']) for period in periods]
    # individual breaks saved by replay.py (process_individual), (n_breaks, n_times, n_states), first ones as for the real per-break curves
    breaks = np.load(out_dir / f'rest-seq-{session}-probas.npz')['probas'][:n_breaks_used(subject, session)] if process_individual else None
    breaks_alpha_freq = alpha_freqs[periods.index('inter')]
    # play probabilities saved by play.py, (n_times, n_states), with the transition matrix of the reordered sequence
    pl = np.load(play_dir / f'{subject}-{session}_play_probas.npz')
    play, play_tf, play_max_lag, play_alpha_freq = pl['probas'], pl['tf'], int(pl['max_lag']), alpha_from_npz(pl['alpha_freq'])

    # shifts run in parallel; each gets its own seed drawn from the subject generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_SHIFT)
    print(f"{subject} session {session}: {N_SHIFT} circular shifts...")
    results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(run_shift)(seed, rests, tf, max_lag, alpha_freqs, play, play_tf, play_max_lag, play_alpha_freq, breaks, breaks_alpha_freq)
        for seed in seeds)
    rest_shift = {period: [res[0][k] for res in results] for k, period in enumerate(periods)}
    play_shift = [res[1] for res in results]
    individual_shift = [res[2] for res in results]
    del results

    # {'fwd', 'bkw'}, each (n_shift, max_lag + 1); sequence breaks concatenated
    for period, draws in rest_shift.items():
        fname = f'shift-cont-rest-inter-{session}.pkl' if period == 'inter' else f'shift-rest-{period}-{session}.pkl'
        save_null(out_dir / fname, draws)
    if process_individual:  # individual breaks, averaged over breaks
        save_null(out_dir / f'shift-rest-inter-{session}.pkl', individual_shift)
    # next to the real play curves
    save_null(play_fname, play_shift)

    del rests, probas, play
    gc.collect()

if is_cluster:
    # Check that SLURM_ARRAY_TASK_ID is available and use it to get the subject
    try:
        subject_num = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        subject = subjects[subject_num]
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
    except (IndexError, ValueError, TypeError) as e:
        print(f"Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds ({e!r}).")
        sys.exit(1)
    # outside the try: an error of the analysis itself is raised with its traceback
    shift_subject(subject, jobs, verbose)
else:
    jobs = -1
    for subject in subjects:
        shift_subject(subject, jobs, verbose)
