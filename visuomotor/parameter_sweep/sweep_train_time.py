"""Sweep of the training time of the classifiers, every sample from 100 to 300 ms (Fig. 6c).
"""
from pathlib import Path
import os
import sys
import pandas as pd
import mne
import numpy as np
import pickle
import gc
import os.path as op

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of visuomotor/
from config import BIDS, SEQ_LABELS, SESS, SUBJS
from params import get_alpha_period, get_best_params
from replay_common.preprocessing import artifact_to_zero, artifact_to_zero_epochs, bad_mask
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensured
from utils import check_channels, epochs_bad_mask, fit_label_pipeline, predict_rest, scale_samples, transition_matrix

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True
overwrite = True

random_state = 42
max_lag = 50
N_SHUF = 120 # all 5! orderings of the states: row 0 is the real one, the 119 others the permutation null, needed for the contours of plot_train_time.py
jobs = -1

# every sample of the training epochs between these two times (ms after stimulus onset) is a training time point
train_tmin, train_tmax = 100, 300

session = sessions[0] # only session 01 for now

data_type = 'preprocessed_for_tdlm'

best = get_best_params(session) # parameters of the best grid search combination, see params.py

def process_subject(subject, jobs, verbose):

    out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep' / subject / 'data')
    if op.exists(out_dir / f'train-time-{session}.pkl') and not overwrite:
        print("Training time sweep already processed.")
        return

    # per-subject generator, same as replay.py, so the null draws are the same
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    rest_dir = BIDS / 'derivatives'/ 'preprocessed' / data_type / 'meg' / subject

    raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)
    raws_og = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
    rdm_events_og = np.load(raw_dir / f"orig-rdm-{session}-events.npy", allow_pickle=False)

    picks = mne.pick_types(raws_og.info, meg=True, ref_meg=False, exclude='bads')
    train_chs = [raws_og.ch_names[i] for i in picks] # the rest data must have these channels, in this order
    epochs_og = mne.Epochs(raws_og, rdm_events_og, event_id=None, tmin=-0.1, tmax=0.6, baseline=None, preload=True, picks=picks, verbose=verbose)

    Xtrain = epochs_og.get_data()
    ytrain = epochs_og.events[:, 2] % 10
    times = epochs_og.times
    labels = [1, 2, 3, 4, 5]

    # training time points, every sample between train_tmin and train_tmax (half a sample of tolerance for the float times)
    half_sample = 0.5 / epochs_og.info['sfreq']
    train_idxs = np.where((times >= train_tmin / 1000 - half_sample) & (times <= train_tmax / 1000 + half_sample))[0]
    train_times = np.round(times[train_idxs] * 1000).astype(int)
    print(f"Training time points (ms): {train_times}")

    # active null data, the same draws as in replay.py and grid_search.py
    active_null = epochs_og.copy().crop(tmax=0).get_data()
    rand_idx = rng.integers(0, active_null.shape[-1], size=active_null.shape[0])
    active_null = active_null[np.arange(active_null.shape[0]), :, rand_idx]
    null_data = active_null.copy()
    print(f'Null data shape: {null_data.shape}')

    behav = pd.read_csv(BIDS / subject / f"ses-{session}" / "beh" / f"{subject}_ses-{session}_task-pSRT_beh.tsv", sep='\t')
    behav = behav[behav['trial_type'].isin(SEQ_LABELS)]
    seq_behav = np.array(behav.stimulus.to_list())
    T_true = transition_matrix(seq_behav - 1, n_states=5)

    del raws_og, epochs_og
    gc.collect()

    # data of every period (rests and play), (n_channels, n_times), loaded once and reused for every training time
    # rest_bad[period]: (n_times,) samples in OSL bad segments, whose probabilities are set to NaN (left out of compute_1step_alpha)
    rest_data, rest_bad = dict(), dict()
    if not (subject == 'sub-02' and session == '01'): # no resting data for sub-02 session 01
        for period in ['pre', 'post']:
            raw_rest = mne.io.read_raw(rest_dir / f'rest-{period}-{session}-raw.fif', verbose=verbose)
            check_channels(raw_rest, train_chs, f'rest-{period}-{session}-raw.fif')
            rest_data[period], _ = artifact_to_zero(raw_rest.get_data())
            rest_bad[period] = bad_mask(raw_rest)
            del raw_rest
    # sequence breaks, concatenated in time
    seq_epochs = mne.read_epochs(rest_dir / f'rest-seq-{session}-epo.fif', verbose=verbose).crop(0, 4)
    check_channels(seq_epochs, train_chs, f'rest-seq-{session}-epo.fif')
    rest_bad['inter'] = epochs_bad_mask(seq_epochs)[:49].ravel()
    seq_rest, _ = artifact_to_zero_epochs(seq_epochs.get_data())
    del seq_epochs
    rest_data['inter'] = np.concatenate(list(seq_rest[:49]), axis=-1)
    # play, the reordered task data as in play.py, with the transition matrix of its own sequence
    reordered_raw = mne.io.read_raw_fif(raw_dir / f"reordered-{session}-raw.fif", preload=True, verbose=verbose)
    reord_events = np.load(raw_dir / f"reordered-{session}-events.npy", allow_pickle=False)
    picks = mne.pick_types(reordered_raw.info, meg=True, ref_meg=False, exclude='bads')
    epochs_reord = mne.Epochs(reordered_raw, reord_events, event_id=None, tmin=-1, tmax=1, baseline=None, preload=True, picks=picks, verbose=verbose)
    rest_data['play'] = reordered_raw.get_data(picks=picks)
    rest_bad['play'] = np.zeros(rest_data['play'].shape[1], dtype=bool) # trials in bad segments already left out by cut_and_reorder.py
    sequence = (epochs_reord.events[:, 2] % 10) - 1
    # transition matrix of every period
    tfs = {period: T_true for period in rest_data}
    tfs['play'] = transition_matrix(sequence, n_states=5)
    del reordered_raw, epochs_reord
    gc.collect()

    # the other parameters are the best ones of the grid search
    # alpha period of every period: for 'period' the IAF of each period, 'custom' the pre-task one (see params.py)
    alpha_periods = {period: get_alpha_period(best['alpha'], subject, session, period) for period in rest_data}

    # seq[period] = (fwd, bkw), each (n_train_times, n_perms, n_lags), row 0 of the perm axis being the real transition matrix
    seq = {period: ([], []) for period in rest_data}
    for itime, (train_idx, train_time) in enumerate(zip(train_idxs, train_times)):
        print(f"Training time {itime + 1}/{len(train_times)}: {train_time} ms...")
        label_pipelines = [fit_label_pipeline(Xtrain, ytrain, null_data, train_idx, label, best['l1_lambda'], best['class_weight'], best['scaler']) for label in labels]
        for period, rest in rest_data.items():
            # each period scaled on its own for scaler = 'scalefunc' (unchanged otherwise)
            preds_array = predict_rest(label_pipelines, scale_samples(rest, best))
            preds_array[rest_bad[period]] = np.nan # samples in OSL bad segments, left out of compute_1step_alpha
            fwd, bkw = compute_1step_alpha(preds_array, tfs[period], alpha_period=alpha_periods[period], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            seq[period][0].append(np.asarray(fwd))
            seq[period][1].append(np.asarray(bkw))
            del preds_array
        del label_pipelines
        gc.collect()
    seq = {period: (np.array(fwd), np.array(bkw)) for period, (fwd, bkw) in seq.items()}

    with open(out_dir / f'train-time-{session}.pkl', 'wb') as f:
        pickle.dump(dict(train_times=train_times, seq=seq, params=best), f)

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
