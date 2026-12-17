"""Rest data of the Buch et al. 2021 dataset: pre-training, inter-practice and post-training rest.

Pre- and post-training rest (runs 1 and 3, 6 min each) go through the recipe of buch_cut_and_reorder.py (1-100 Hz, notch
60 Hz, ICA, 200 Hz); with zca each is whitened with its own covariance, as one block. The 36 inter-practice rests
(StartRest -> StopRest, 10 s each) are cut from the training run saved by buch_cut_and_reorder.py, already whitened
block by block in its _zca version, and concatenated with the bounds of every rest.

Saved per subject, in BUCH_DERIV / preprocessed / subject:
  rest-pre{suffix}-raw.fif, rest-post{suffix}-raw.fif
  rest-inter{suffix}.npz            X (n_times, n_channels), bounds (n_rests, 2) [start, stop), trials (n_rests,)

    python buch_preproc_rest.py
"""
import os
import os.path as op
import sys
import gc
import numpy as np
import mne

from buch_base import SEQ_LEN, SFREQ
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, RUN_POST_REST, RUN_PRE_REST, clean_run, concat_segments,
                               load_events, trial_bounds, whitened_copy)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
zca = True # also the ZCA-whitened rest (_zca files)

# for single subject
subject = subjects[0]

overwrite = True
jobs = -1

def process_subject(subject, jobs, verbose):

    raw_dir = ensured(BUCH_DERIV / 'preprocessed' / subject)
    suffixes = [''] + (['_zca'] if zca else [])

    # --- pre- and post-training rest, one block each ---
    for run, label in [(RUN_PRE_REST, 'pre'), (RUN_POST_REST, 'post')]:
        if not op.exists(raw_dir / f'rest-{label}-raw.fif') or overwrite:
            raw = clean_run(subject, run, 'rest', raw_dir / f'rest-{label}-ica.fif', jobs, verbose)
            raw.save(raw_dir / f'rest-{label}-raw.fif', overwrite=True, fmt='double', verbose=verbose)
        else:
            raw = mne.io.read_raw_fif(raw_dir / f'rest-{label}-raw.fif', preload=True, verbose=verbose)
        if zca and (not op.exists(raw_dir / f'rest-{label}_zca-raw.fif') or overwrite):
            whitened_copy(raw, [(0, raw.n_times)]).save(raw_dir / f'rest-{label}_zca-raw.fif', overwrite=True, fmt='double', verbose=verbose)
        print(f"{subject}: {label}-training rest, {raw.times[-1]:.0f} s")
        del raw
        gc.collect()

    # --- inter-practice rest, cut from the training run ---
    events = load_events(subject)
    rests = trial_bounds(events, 'StartRest', 'StopRest')
    for suffix in suffixes:
        if op.exists(raw_dir / f'rest-inter{suffix}.npz') and not overwrite:
            print(f"Inter-practice rest{suffix} already processed.")
            continue
        if not op.exists(raw_dir / f'training{suffix}-raw.fif'):
            print(f"{subject}: training{suffix}-raw.fif not found, run buch_cut_and_reorder.py first.")
            continue
        data = mne.io.read_raw_fif(raw_dir / f'training{suffix}-raw.fif', verbose=verbose).get_data().T
        segments, trials = [], []
        for trial, (start, stop) in rests.items():
            a, b = max(int(round(start * SFREQ)), 0), min(int(round(stop * SFREQ)), len(data))
            if b - a < SEQ_LEN:
                continue
            segments.append(data[a:b])
            trials.append(trial)
        X, bounds = concat_segments(segments)
        np.savez_compressed(raw_dir / f'rest-inter{suffix}.npz', X=X, bounds=bounds, trials=np.array(trials), sfreq=SFREQ)
        print(f"{subject}: {len(trials)} inter-practice rests{suffix}, {len(X) / SFREQ:.0f} s")
        del data, segments, X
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
