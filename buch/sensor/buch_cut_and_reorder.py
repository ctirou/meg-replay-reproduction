"""Training run of the Buch et al. 2021 dataset: preprocessing, keypress epochs and stacked practice segments.

Paper recipe (STAR Methods): band-pass 1-100 Hz, notch 60 Hz, FastICA on 15 PCA components, downsampling to 200 Hz,
sensor level (the 272 CTF gradiometers replace the source parcels of the paper). With zca, the run is also whitened
block by block (every 10-s practice trial and every 10-s inter-practice rest with its own covariance), the sensor-level
stand-in for the per-block LCMV beamformers of the paper; those files carry a _zca suffix.

Saved per subject, in BUCH_DERIV / preprocessed / subject:
  training{suffix}-raw.fif          the cleaned run, the inter-practice rests are cut from it by buch_preproc_rest.py
  practice{suffix}-epo.fif          +/- 150 ms around every keypress, metadata (key, trial, onset), to train the decoders
  practice-decoding{suffix}-epo.fif DECOD_TMIN to DECOD_TMAX (-300 to +400 ms) around every keypress, same metadata, for
                                    the time-resolved decoding of buch_plot_decoding.py only
  stacked{suffix}-raw.fif           200-ms segments around every keypress of the correctly typed 41324, back to back in
                                    typed order: no reordering is needed, the order already being the trained one
  stacked{suffix}-events.npy        (centre sample, trial, key) of every stacked segment

    python buch_cut_and_reorder.py
"""
import os
import os.path as op
import sys
import gc
import numpy as np
import pandas as pd
import mne

from buch_base import DECOD_TMAX, DECOD_TMIN, EPOCH_HALF_S, SEQ_LEN, SFREQ, correct_sequence_mask
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, PLAY_HALF, RUN_TRAINING, clean_run, keypress_table, load_events,
                               training_blocks, whitened_copy)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
zca = True # also the per-block ZCA-whitened run (_zca files)

# for single subject
subject = subjects[0]

overwrite = True
jobs = -1

def process_subject(subject, jobs, verbose):

    raw_dir = ensured(BUCH_DERIV / 'preprocessed' / subject)

    if not op.exists(raw_dir / 'training-raw.fif') or overwrite:
        raw = clean_run(subject, RUN_TRAINING, 'training', raw_dir / 'training-ica.fif', jobs, verbose)
        raw.save(raw_dir / 'training-raw.fif', overwrite=True, fmt='double', verbose=verbose)
    else:
        raw = mne.io.read_raw_fif(raw_dir / 'training-raw.fif', preload=True, verbose=verbose)

    events = load_events(subject)
    variants = [('', raw)]
    if zca:
        if not op.exists(raw_dir / 'training_zca-raw.fif') or overwrite:
            whitened = whitened_copy(raw, training_blocks(events, raw.info['sfreq']))
            whitened.save(raw_dir / 'training_zca-raw.fif', overwrite=True, fmt='double', verbose=verbose)
        else:
            whitened = mne.io.read_raw_fif(raw_dir / 'training_zca-raw.fif', preload=True, verbose=verbose)
        variants.append(('_zca', whitened))

    for suffix, raw_var in variants:

        # --- keypress epochs, the training data of the decoders ---
        def keypress_epochs(tmin, tmax):
            kp = keypress_table(events)
            duration = raw_var.times[-1]
            kp = kp[(kp['onset'] > -tmin) & (kp['onset'] < duration - tmax)].reset_index(drop=True)
            samples = np.round(kp['onset'].to_numpy() * SFREQ).astype(int) + raw_var.first_samp
            # identical timestamps come from simultaneous presses, both are dropped ([repo] do_replay.py)
            dup = np.flatnonzero(np.diff(samples) == 0)
            keep = ~np.isin(np.arange(len(samples)), np.concatenate([dup, dup + 1]))
            kp, samples = kp[keep].reset_index(drop=True), samples[keep]
            kp_events = np.column_stack([samples, np.zeros(len(samples), dtype=int), kp['key'].to_numpy()])
            metadata = pd.DataFrame(dict(key=kp['key'].to_numpy(), trial=kp['trial_number'].to_numpy(), onset=kp['onset'].to_numpy()))
            return mne.Epochs(raw_var, kp_events, tmin=tmin, tmax=tmax, baseline=None, preload=True, reject=None,
                              flat=None, metadata=metadata, event_repeated='drop', verbose=verbose)

        # wider epochs, for the time-resolved decoding only
        decod_epochs = keypress_epochs(DECOD_TMIN, DECOD_TMAX)
        decod_epochs.save(raw_dir / f'practice-decoding{suffix}-epo.fif', overwrite=True, fmt='double', verbose=verbose)
        print(f"{subject}{suffix}: {len(decod_epochs)} keypress epochs from {DECOD_TMIN} to {DECOD_TMAX} s (time-resolved decoding)")
        del decod_epochs

        epochs = keypress_epochs(-EPOCH_HALF_S, EPOCH_HALF_S)
        epochs.save(raw_dir / f'practice{suffix}-epo.fif', overwrite=True, fmt='double', verbose=verbose)
        print(f"{subject}{suffix}: {len(epochs)} keypress epochs")

        # --- stacked segments around the keypresses of the correctly typed sequences ---
        metadata = epochs.metadata.reset_index(drop=True)
        correct = metadata.iloc[correct_sequence_mask(metadata['key'].to_numpy().astype(int), metadata['trial'].to_numpy())]
        data = raw_var.get_data()
        segments, stacked_events, cursor = [], [], 0
        for _, row in correct.iterrows():
            centre = int(round(row['onset'] * SFREQ))
            if centre - PLAY_HALF < 0 or centre + PLAY_HALF > data.shape[1]:
                continue
            segments.append(data[:, centre - PLAY_HALF: centre + PLAY_HALF])
            stacked_events.append([cursor + PLAY_HALF, int(row['trial']), int(row['key'])])
            cursor += 2 * PLAY_HALF
        stacked = mne.io.RawArray(np.concatenate(segments, axis=1), raw_var.info, verbose=verbose)
        stacked.save(raw_dir / f'stacked{suffix}-raw.fif', overwrite=True, fmt='double', verbose=verbose)
        np.save(raw_dir / f'stacked{suffix}-events.npy', np.array(stacked_events), allow_pickle=False)
        print(f"{subject}{suffix}: {len(stacked_events)} stacked keypresses ({len(stacked_events) // SEQ_LEN} sequences)")

        del epochs, data, segments, stacked
        gc.collect()

    del raw, variants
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
