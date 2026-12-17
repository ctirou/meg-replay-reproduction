"""Preprocessing (Fig. 2): OSL bad channels and segments on the raw files, resampling to 100 Hz, 0.5 Hz high-pass,
ICA. Writes the task data (orig-<session>-raw.fif and its events), the epochs of the breaks after the sequence and the
random blocks (rest-seq-<session>-epo.fif, rest-rdm-<session>-epo.fif, 0-5 s) and the pre- and post-task rest
(rest-pre-<session>-raw.fif, rest-post-<session>-raw.fif), in derivatives/preprocessed/preprocessed_for_tdlm.
"""
import sys
import os
import os.path as op
import mne
from mne.io import read_raw_fif
import gc
import numpy as np
from mne_bids import find_matching_paths
import pandas as pd

from config import BIDS, EVENTS_RD, EVENTS_SEQ, HOME, SESS, SUBJS
from replay_common.ica import apply_ica
from replay_common.utils import ensured
from utils import apply_osl_bads, detect_osl_bads_files, rest_events_per_run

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
iir_params = dict(order=1, ftype='butter')
ica_n_components = 30 # 150 in the paper
ica_max_iterations = 1000
random_state = 42

detect_osl_bads = True
overwrite_osl = True # True to run the OSL detection again; it also runs again when its parameters change

ica_reject = None
reject_param = None

# passed to apply_ica() of replay_common/ica.py (see its docstring for the other options)
ica_kwargs = dict(ica_mode='auto',  # 'manual' to reload the saved ICA and use the hand-edited status in the tsv
                  n_components=ica_n_components,
                  eog_channels=('UADC010-2800', 'UADC011-2800'),  # horizontal and vertical EOG (CTF ADC channels)
                  plot_sources=False,  # no plots of the component time courses, as apply_ica of base.py
                  verbose='error')

ica_mode = True
filtering_mode = True
resampling_mode = True
process_resting = True

# for single subject/session
subject = subjects[0]
session = sessions[0]

data_type = 'preprocessed_for_tdlm'

overwrite = True
overwrite_epochs = True
jobs = -1

def process_subject(subject, jobs, verbose):

    for session in sessions:

        raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)

        # Find all files for the given subject and task, regardless of run number
        task = "pSRT"
        raw_paths = find_matching_paths(
            bids_root,
            subjects=subject[-2:],
            sessions=session,
            tasks=task,
            datatypes='meg',
            suffixes=suffix,
            extensions=[".fif"])
        raw_fnames = [file.fpath for file in raw_paths[1:]] # ignore first file (tutorial and training)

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

        if not op.exists(raw_dir / f"orig-{session}-raw.fif") or overwrite:
            all_raws = []
            ica_tables = []
            ica_dir = ensured(raw_dir / "ica")
            figures_dir = ica_dir / "figures"
            # task triggers + rest onsets, detected at the original sfreq on the concatenated runs, split per run
            events_per_run = rest_events_per_run(raw_fnames, verbose)
            all_events = []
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

        tmin, tmax = 0, 5
        picks = mne.pick_types(raws.info, meg=True, ref_meg=False, exclude='bads')

        # --- create random epochs ---
        if not op.exists(raw_dir / f'rest-rdm-{session}-epo.fif') or overwrite_epochs:
            if any(event in [e[2] for e in events] for event in EVENTS_RD):
                # -- create random rest epochs --
                epochs_rest_rdm = mne.Epochs(raws, events=events, event_id=[404], tmin=tmin, tmax=tmax, baseline=None, preload=True, picks=picks, reject=None, reject_by_annotation=False, on_missing='ignore', verbose=verbose)
                epochs_rest_rdm.save(raw_dir / f'rest-rdm-{session}-epo.fif', overwrite=True)
                print(f"Shape of random rest epochs in session {session}", epochs_rest_rdm.get_data().shape)
            else:
                print("No random events found in the raw file.")
        else:
            print("Random rest epochs already processed.")

        # --- create sequence epochs ---
        if not op.exists(raw_dir / f'rest-seq-{session}-epo.fif') or overwrite_epochs:
            if any(event in [e[2] for e in events] for event in EVENTS_SEQ):
                # -- create sequence rest epochs --
                epochs_rest_seq = mne.Epochs(raws, events=events, event_id=[402], tmin=tmin, tmax=tmax, baseline=None, preload=True, picks=picks, reject=None, reject_by_annotation=False, on_missing='ignore', verbose=verbose)
                epochs_rest_seq.save(raw_dir / f'rest-seq-{session}-epo.fif', overwrite=True)
                print(f"Shape of sequence rest epochs in session {session}:", epochs_rest_seq.get_data().shape)
            else:
                print("No sequence events found in the raw file.")
        else:
            print("Sequence rest epochs already processed.")

        del raws
        gc.collect()

        if process_resting and not (subject == "sub-02" and session == "01"):  # sub-02 has no resting state data for session 1, skip it
            task = 'rest'
            raw_paths = find_matching_paths(
                bids_root,
                subjects=subject[-2:],
                sessions=session,
                tasks=task,
                datatypes='meg',
                suffixes=suffix,
                extensions=[".fif"])

            ica_tables_rest = []
            ica_dir = ensured(raw_dir / "ica")
            figures_dir = ica_dir / "figures"
            for irest, raw_path in enumerate(raw_paths):
                fname = f"rest-pre-{session}-raw.fif" if irest == 0 else f"rest-post-{session}-raw.fif"
                if not op.exists(raw_dir / fname) or overwrite:
                    raw = read_raw_fif(raw_path.fpath, preload=True, verbose=verbose)
                    if detect_osl_bads:
                        apply_osl_bads(raw, osl_bads, osl_annotations, raw_path.fpath)
                    # 1. resample
                    if resampling_mode:
                        raw.resample(raw_resample_sfreq, npad='auto', n_jobs=jobs, verbose=verbose)
                    # 2. filter
                    if filtering_mode:
                        raw.filter(l_freq=l_freq, h_freq=h_freq, method='iir', iir_params=iir_params, n_jobs=jobs)
                    # 3. ICA: fitted on a 1 Hz high-passed copy, applied to raw
                    if ica_mode:
                        filt_raw = raw.copy().filter(l_freq=1.0, h_freq=None, method='iir', iir_params=iir_params, n_jobs=jobs) # use stricter filter hp = 1hz
                        raw, ica_table = apply_ica(filt_raw, label=raw_path.fpath.name, raw=raw, path_ica=ica_dir,
                                                   path_figures=figures_dir, **ica_kwargs)
                        ica_tables_rest.append(ica_table)
                        del filt_raw
                        gc.collect()
                    raw.pick(picks)
                    raw.save(raw_dir / fname, overwrite=True)
                    del raw
                    gc.collect()
                else:
                    print(f"Raw file {fname} already processed.")
            if ica_tables_rest:
                pd.concat(ica_tables_rest, ignore_index=True).to_csv(ica_dir / f"ica_components-rest-{session}.tsv", sep='\t', index=False)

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
