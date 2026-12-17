"""Replay detection on the practice data themselves (Buch et al. 2021), the positive control of buch_replay.py.

The detection of buch_replay.py is run where the sequence is certainly present:
  practice  the continuous practice periods (StartPractice -> StopPractice, 10 s each);
  stacked   the 200-ms segments around every keypress of the correctly typed 41324, back to back in typed order, from
            buch_cut_and_reorder.py: a 41324 then spans 5 x 200 ms = 1 s.
The decoders were trained on these same keypresses, so the practice trials are split into 6 blocks of consecutive trials,
each tested with a decoder refitted on the keypresses of the other blocks, with the hyper-parameters and theta that
buch_replay.py selected. Run buch_replay.py first.

Saved in BUCH_DERIV / play / data / {subject}_play{suffix}.npz: rates (condition, target, duration).

    python buch_play.py
"""
import os
import sys
import gc
import numpy as np
import os.path as op

from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, PLAY_CONDS, TARGETS, TSCLS, load_events, load_play,
                               load_practice, play_fold_decoders, play_rates, trial_bounds)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
overwrite = True

suffix = '_zca' # as in buch_replay.py
original = True
jobs = -1

# test
subject = subjects[1]

out_dir = ensured(BUCH_DERIV / 'play' / 'data')

def process_subject(subject, jobs, verbose):

    raw_dir = BUCH_DERIV / 'preprocessed' / subject
    replay_fname = BUCH_DERIV / 'replay' / subject / 'data' / f'replay{suffix}.npz'

    if op.exists(out_dir / f'{subject}_play{suffix}.npz') and not overwrite:
        print(f"Play for {subject}{suffix} already processed.")
        return
    if not op.exists(replay_fname):
        print(f"{subject}: {replay_fname.name} not found (no decoder), skipped.")
        return

    saved = np.load(replay_fname, allow_pickle=True)
    params, theta = saved['params'].item(), float(saved['theta'])
    X, y, metadata = load_practice(raw_dir / f'practice{suffix}-epo.fif', verbose)
    training, stacked, stacked_events = load_play(raw_dir, suffix, verbose)
    practice = trial_bounds(load_events(subject), 'StartPractice', 'StopPractice')

    folds = play_fold_decoders(params, X, y, metadata, practice)
    rates = play_rates(folds, theta, training, stacked, stacked_events, practice, original) # (condition, target, duration)
    np.savez(out_dir / f'{subject}_play{suffix}.npz', rates=rates, tscls=np.array(TSCLS), conditions=np.array(PLAY_CONDS),
             targets=np.array(list(TARGETS)))
    i50, i1s = TSCLS.index(2), TSCLS.index(40)
    print(f"{subject}: forward practice {rates[0, 0, i50]:.2f}/s at 50 ms, stacked {rates[1, 0, i1s]:.2f}/s at 1 s")

    del X, training, stacked, folds
    gc.collect()

if is_cluster:
    # Check that SLURM_ARRAY_TASK_ID is available and use it to get the subject
    try:
        subject_num = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        subject = subjects[subject_num]
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        process_subject(subject, jobs, verbose)
    except (IndexError, ValueError) as e:
        print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
        sys.exit(1)
else:
    jobs = -1
    for subject in subjects:
        process_subject(subject, jobs, verbose)
