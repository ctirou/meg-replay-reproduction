"""Task data (Fig. 2): the task runs preprocessed as in preproc_rest.py (orig-<session>-raw.fif), the random and
sequence events matched to the behavioural file (orig-rdm-<session>-events.npy, orig-seq-<session>-events.npy), and the
play data: 20 samples (200 ms) of every sequence trial, from 10 samples after the stimulus trigger, put end to end in
the order of the trials (reordered-<session>-raw.fif).
"""
import os
import os.path as op
import sys
import mne
from mne.io import read_raw_fif
import gc
import numpy as np
from mne_bids import find_matching_paths
import pandas as pd
from Levenshtein import editops

from config import BIDS, EVENTS_RD, EVENTS_SEQ, HOME, SESS, SUBJS
from replay_common.ica import apply_ica
from replay_common.preprocessing import overlaps_bad, reorder
from replay_common.utils import ensured
from utils import apply_osl_bads, detect_osl_bads_files, int_to_unicode, rest_events_per_run

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

bids_root = BIDS
behav_dir = HOME / 'all_logs'
subjects = SUBJS
sessions = SESS
suffix = "meg"
verbose = True

l_freq = 0.5
h_freq = None
raw_resample_sfreq = 100

spatial_filter = None
spatial_filter = "ica"
ica_algorithm = 'fastica'
# ica_algorithm = 'picard'
iir_params = dict(order=1, ftype='butter')
ica_n_components = 30 # 150 in the paper
ica_max_iterations = 1000
random_state = 42

detect_osl_bads = True
overwrite_osl = False # True to run the OSL detection again; it also runs again when its parameters change

ica_reject = None
reject_param = None

# passed to apply_ica() of replay_common/ica.py (see its docstring for the other options)
ica_kwargs = dict(ica_mode='auto',  # 'manual' to reload the saved ICA and use the hand-edited status in the tsv
                  n_components=ica_n_components,
                  eog_channels=('UADC010-2800', 'UADC011-2800'),  # horizontal and vertical EOG (CTF ADC channels)
                  plot_sources=False,  # no plots of the component time courses, as apply_ica of base.py
                  verbose='error')

use_ar = False
ica_mode = True
filtering_mode = True
resampling_mode = True

# for single subject/session
subject = subjects[0]
session = sessions[0]

data_type = 'preprocessed_for_tdlm'

overwrite = True
jobs = -1

def process_subject(subject, jobs, verbose):

    for session in sessions:

        raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)
        task = "pSRT"

        # Find all files for the given subject and task, regardless of run number
        raw_paths = find_matching_paths(
            bids_root,
            subjects=subject[-2:],
            sessions=session,
            tasks=task,
            datatypes='meg',
            suffixes=suffix,
            extensions=[".fif"])

        raw_fnames = [file.fpath for file in raw_paths[1:]] # ignore first file (tutorial and training)

        if not op.exists(raw_dir / f"orig-{session}-raw.fif") or overwrite:

            all_raws = []
            ica_tables = []
            ica_dir = ensured(raw_dir / "ica")
            figures_dir = ica_dir / "figures"
            # task triggers + rest onsets, detected at the original sfreq on the concatenated runs, split per run
            events_per_run = rest_events_per_run(raw_fnames, verbose)
            all_events = []
            # 1. bad channels and segments with OSL, at the original sfreq, before resampling, filtering and ICA
            # (the bad channels pooled over the task and rest files of the session, results saved in raw_dir/osl)
            if detect_osl_bads:
                rest_fnames = [file.fpath for file in find_matching_paths(bids_root, subjects=subject[-2:], sessions=session,
                                                                         tasks='rest', datatypes='meg', suffixes=suffix,
                                                                         extensions=[".fif"])]
                if not rest_fnames:  # e.g. sub-02 ses-01, recorded without rest
                    print(f"    WARNING: {subject} ses-{session}: no rest file, OSL bad channels from the task runs only")
                osl_bads, osl_annotations = detect_osl_bads_files(raw_fnames + rest_fnames, raw_dir / "osl",
                                                                  iir_params=iir_params, overwrite=overwrite_osl,
                                                                  n_jobs=jobs)

            for raw_fname, run_events in zip(raw_fnames, events_per_run):
                raw = read_raw_fif(raw_fname, preload=True, verbose=verbose)
                if detect_osl_bads:
                    apply_osl_bads(raw, osl_bads, osl_annotations, raw_fname)
                # 2. resample (the events with it)
                if resampling_mode:
                    raw, run_events = raw.resample(raw_resample_sfreq, npad='auto', n_jobs=jobs, events=run_events, verbose=verbose)
                # 3. filter
                if filtering_mode:
                    raw.filter(l_freq=l_freq, h_freq=h_freq, method='iir', iir_params=iir_params, n_jobs=jobs)
                # 4. ICA: fitted on a 1 Hz high-passed copy, applied to raw
                if ica_mode:
                    filt_raw = raw.copy().filter(l_freq=1.0, h_freq=None, method='iir', iir_params=iir_params, n_jobs=jobs) # use stricter filter hp = 1hz
                    raw, ica_table = apply_ica(filt_raw, label=raw_fname.name, raw=raw, path_ica=ica_dir,
                                               path_figures=figures_dir, **ica_kwargs)
                    ica_tables.append(ica_table)
                    del filt_raw
                    gc.collect()
                all_raws.append(raw)
                all_events.append(run_events)
                del raw
                gc.collect()
            # events in the sample frame of the concatenated raw (before concatenate_raws, which modifies all_raws[0])
            events = mne.concatenate_events(all_events, [r.first_samp for r in all_raws], [r.last_samp for r in all_raws])
            for raw in all_raws:
                # raw.info['dev_head_t'] = mne.transforms.Transform('meg', 'head', np.eye(4)) # set all dev_head_t to identity to avoid issues with concatenation
                raw.info['dev_head_t'] = all_raws[0].info['dev_head_t'] # set all dev_head_t to the same value to avoid issues with concatenation
            raws = mne.concatenate_raws(all_raws, verbose=verbose)
            raws.save(raw_dir / f"orig-{session}-raw.fif", overwrite=True, verbose=verbose)
            if ica_tables:
                pd.concat(ica_tables, ignore_index=True).to_csv(ica_dir / f"ica_components-task-{session}.tsv", sep='\t', index=False)
            np.save(raw_dir / f"orig-{session}-events.npy", events, allow_pickle=False)
            del all_raws
            gc.collect()
        else:
            raws = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
            events = np.load(raw_dir / f"orig-{session}-events.npy", allow_pickle=False)

        # separate random and sequence events
        rdm_idx = np.where(np.isin(events[:, 2], EVENTS_RD))[0]
        seq_idx = np.where(np.isin(events[:, 2], EVENTS_SEQ))[0]
        rdm_events = events[rdm_idx]
        seq_events = events[seq_idx]
        print(f"Number of random events: {len(rdm_events)}")
        print(f"Number of sequence events: {len(seq_events)}")

        fname = bids_root / subject / f"ses-{session}" / 'beh' / f'{subject}_ses-{session}_task-pSRT_beh.tsv'
        behav_df = pd.read_csv(fname, sep='\t', header=0)
        behav_df['trigger_stim'] = behav_df['trigger_stim'].ffill()

        rdm_df = behav_df[behav_df['trial_type'] == 'random']
        seq_df = behav_df[behav_df['trial_type'].isin(['deterministic', 'high_prob', 'medium_prob', 'low_prob', 'pseudo-random'])]

        for label, ev_arr, df_sub in [('seq', seq_events, seq_df), ('rdm', rdm_events, rdm_df)]:
            changes = editops(int_to_unicode(ev_arr[:, 2]), int_to_unicode(np.array(df_sub['trigger_stim'].values.astype(int))))
            print(f"{label} editops changes: {len(changes)}")
            if len(changes) > 0:
                del_from_events = []
                for change in changes:
                    if change[0] in ('delete', 'replace'):
                        del_from_events.append(change[1])
                ev_arr = np.delete(ev_arr, del_from_events, axis=0)
            if label == 'seq':
                seq_events = ev_arr
            else:
                rdm_events = ev_arr

        np.save(raw_dir / f'orig-rdm-{session}-events.npy', rdm_events, allow_pickle=False)
        np.save(raw_dir / f'orig-seq-{session}-events.npy', seq_events, allow_pickle=False)

        # keep only last digit of event code to match with behavioral data
        rdm_events[:, 2] = rdm_events[:, 2] % 10
        seq_events[:, 2] = seq_events[:, 2] % 10

        # shift event codes to center around 200 ms
        rdm_events[:, 0] += 10
        seq_events[:, 0] += 10

        # the trials whose window of reorder() overlaps a BAD_ annotation (OSL bad segments) are left out: the
        # reordered raw is built from arrays and keeps no annotation
        nsamples = 20
        bad_trials = overlaps_bad(raws, seq_events, 0, (nsamples - 1) / raws.info['sfreq'])
        print(f"{bad_trials.sum()}/{len(seq_events)} sequence trial(s) in bad segments left out of the reordered data")
        seq_events = seq_events[~bad_trials]

        # no reordering here, only cutting
        reordered_raw, _, reord_events = reorder(seq_events, seq_events, raws, dur=0, nsamples=nsamples)
        np.save(raw_dir / f"reordered-{session}-events.npy", reord_events, allow_pickle=False)
        reordered_raw.save(raw_dir / f"reordered-{session}-raw.fif", overwrite=True, verbose=verbose)

        del raws, reordered_raw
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
    process_subject(subject, jobs, verbose)
else:
    jobs = -1
    for subject in subjects:
            process_subject(subject, jobs, verbose)
