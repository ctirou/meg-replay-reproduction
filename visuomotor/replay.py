"""TDLM on the rest data (Fig. 2c): the classifiers of play.py applied to the pre- and post-task rest and to the breaks
after the sequence blocks (the first 49, 0-4 s each, concatenated in time). Also saves the decoding scores (Fig. 2a)
and the decoded probabilities, read by stats_circular.py.
"""
import os
import sys
import pandas as pd
import mne
from mne.decoding import SlidingEstimator
import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from mne.decoding import cross_val_multiscore
from sklearn.model_selection import StratifiedKFold
import pickle
import gc
import os.path as op

from config import BIDS, SEQ_LABELS, SESS, SUBJS
from parameter_sweep.params import alpha_to_npz, get_alpha_period, get_best_params
from replay_common.preprocessing import artifact_to_zero, artifact_to_zero_epochs, bad_mask
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensured
from utils import (check_channels, epochs_bad_mask, fit_label_pipeline, make_l1_pipeline, predict_rest, scale_samples,
                   transition_matrix)

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True
overwrite = True
process_random = False
process_individual = False # also the sequenceness of every break on its own (rest-seq/rest-rdm files), besides the concatenated breaks

random_state = 42
max_lag = 50
N_SHUF = 120 # all 5! orderings of the states: row 0 is the real one, the 119 others the permutation null
# N_SHUF = 1000 # not possible to do 10000 permutations for every subject, because the number of unique permutations of 5 states is only 120
jobs = -1
l1_lambda = 0.003 # only for the search of the peak decoding time point, as in grid_search.py
seq_train = False # to train on sequence blocks

session = sessions[0] # only session 01 for now

# classifiers and alpha control: the best combination of the grid search (lambda, class weight, scaler, alpha)
# the training time point is still the peak decoding one of each subject
best = get_best_params(session)

# test
subject = subjects[0]

data_type = 'preprocessed_for_tdlm'
out_data_type = 'replay' if not seq_train else 'replay_seq_trained'

def save_probas(fname, probas, tf, seq_fwd, alpha_period, **extra):
    ''' Saves decoded probabilities, (n_times, n_labels) or (n_breaks, n_times, n_labels), with what is needed to recompute their sequenceness.
    alpha_freq: the alpha period in samples given to compute_1step_alpha, NaN for none (read back with params.alpha_from_npz).'''
    # max_lag is read from the result, so it always matches what compute_1step used
    np.savez(fname, probas=probas, tf=tf, max_lag=seq_fwd.shape[-1] - 1, alpha_freq=alpha_to_npz(alpha_period), **extra)

def process_subject(subject, jobs, verbose):

    # per-subject generator, so null draws don't depend on which subjects ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    rest_dir = BIDS / 'derivatives'/ 'preprocessed' / data_type / 'meg' / subject
    out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / subject / 'data')

    raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)
    raws_og = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
    events_og = np.load(raw_dir / f"orig-rdm-{session}-events.npy", allow_pickle=False) if not seq_train \
        else np.load(raw_dir / f"orig-seq-{session}-events.npy", allow_pickle=False)

    picks = mne.pick_types(raws_og.info, meg=True, ref_meg=False, exclude='bads')
    train_chs = [raws_og.ch_names[i] for i in picks] # the rest data must have these channels, in this order
    epochs_og = mne.Epochs(raws_og, events_og, event_id=None, tmin=-0.1, tmax=0.6, baseline=None, preload=True, picks=picks, verbose=verbose)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # get peak decoding timepoint
    X = epochs_og.get_data()
    y = epochs_og.events[:, 2] % 10
    # C from the size of a training fold
    n_train = len(y) - len(y) // skf.get_n_splits()
    # one-vs-rest over the 5 labels to find the best time point, like the per-label decoders below
    clf = SlidingEstimator(OneVsRestClassifier(make_l1_pipeline(n_train, l1_lambda)), n_jobs=jobs, verbose=verbose)
    scores = cross_val_multiscore(clf, X, y, cv=skf, verbose=verbose)
    times = epochs_og.times
    mean_scores = np.mean(scores, axis=0)
    np.save(out_dir / f'mean_scores_{session}.npy', mean_scores)
    valid_times = np.where((times > 0) & (times <= 0.2))[0]
    best_time = valid_times[np.argmax(mean_scores[valid_times])]

    # active null data
    active_null = epochs_og.copy().crop(tmax=0).get_data()
    # active_null, n_rejects = artifact_to_zero_epochs(null_data)
    rand_idx = rng.integers(0, active_null.shape[-1], size=active_null.shape[0])
    active_null = active_null[np.arange(active_null.shape[0]), :, rand_idx]
    null_data = active_null.copy()
    print(f'Null data shape: {null_data.shape}')

    # alpha period in samples of every period: for 'period' the IAF of each period, 'custom' the pre-task one (see params.py)
    # the random breaks take that of the sequence breaks
    alpha = {period: get_alpha_period(best['alpha'], subject, session, period) for period in ['pre', 'post', 'inter']}
    print(f"Alpha periods (samples): {alpha}")

    labels = [1, 2, 3, 4, 5]

    Xtrain = epochs_og.get_data()
    ytrain = epochs_og.events[:, 2] % 10

    # fit one pipeline per label; reused for every rest segment below
    label_pipelines = [fit_label_pipeline(Xtrain, ytrain, null_data, best_time, label, best['l1_lambda'], best['class_weight'], best['scaler']) for label in labels]

    # seq_events = np.load(raw_dir / f"orig-seq-{session}-events.npy", allow_pickle=False)[:, 2] % 10
    # T_true = transition_matrix(seq_events - 1, n_states=5)
    behav = pd.read_csv(BIDS / subject / f"ses-{session}" / "beh" / f"{subject}_ses-{session}_task-pSRT_beh.tsv", sep='\t')
    behav = behav[behav['trial_type'].isin(SEQ_LABELS)]
    seq_behav = np.array(behav.stimulus.to_list())
    T_true = transition_matrix(seq_behav - 1, n_states=5)

    del raws_og, epochs_og, X, y
    gc.collect()

    if not (subject == 'sub-02' and session == '01'): # no resting data for sub-02 session 01

        if not op.exists(out_dir / f'rest-pre-{session}.pkl') or overwrite:
            # resting data 1
            print("Processing pre-task resting data...")
            raw_rest = mne.io.read_raw(rest_dir / f'rest-pre-{session}-raw.fif', verbose=verbose)
            check_channels(raw_rest, train_chs, f'rest-pre-{session}-raw.fif')
            resting1 = raw_rest.get_data()
            resting1, _ = artifact_to_zero(resting1)
            preds_array = predict_rest(label_pipelines, scale_samples(resting1, best))
            preds_array = preds_array.T # positive class predictions, (n_labels, n_times)
            # samples in OSL bad segments: NaN, left out of the regressions of compute_1step_alpha
            preds_array[:, bad_mask(raw_rest)] = np.nan
            del raw_rest
            # fwd1, bkw1 = tdlm.compute_1step(preds_array.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            fwd1, bkw1 = compute_1step_alpha(preds_array.T, T_true, alpha_period=alpha['pre'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            rest1 = (fwd1, bkw1)
            with open(out_dir / f'rest-pre-{session}.pkl', 'wb') as f:
                pickle.dump(rest1, f)
            save_probas(out_dir / f'rest-pre-{session}-probas.npz', preds_array.T, T_true, fwd1, alpha['pre'])
            del preds_array, fwd1, bkw1
            gc.collect()
        else:
            print("Resting data already processed.")

        if not op.exists(out_dir / f'rest-post-{session}.pkl') or overwrite:
            # resting data 2
            print("Processing post-task resting data...")
            raw_rest = mne.io.read_raw(rest_dir / f'rest-post-{session}-raw.fif', verbose=verbose)
            check_channels(raw_rest, train_chs, f'rest-post-{session}-raw.fif')
            resting2 = raw_rest.get_data()
            resting2, _ = artifact_to_zero(resting2)
            preds_array = predict_rest(label_pipelines, scale_samples(resting2, best))
            preds_array = preds_array.T # positive class predictions, (n_labels, n_times)
            # samples in OSL bad segments: NaN, left out of the regressions of compute_1step_alpha
            preds_array[:, bad_mask(raw_rest)] = np.nan
            del raw_rest
            # fwd2, bkw2 = tdlm.compute_1step(preds_array.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            fwd2, bkw2 = compute_1step_alpha(preds_array.T, T_true, alpha_period=alpha['post'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            rest2 = (fwd2, bkw2)
            with open(out_dir / f'rest-post-{session}.pkl', 'wb') as f:
                pickle.dump(rest2, f)
            save_probas(out_dir / f'rest-post-{session}-probas.npz', preds_array.T, T_true, fwd2, alpha['post'])
            del preds_array, fwd2, bkw2
            gc.collect()
        else:
            print("Resting data already processed.")

    # sequence breaks
    seq_fnames = [f"cont-rest-seq-{session}.pkl"] + ([f"rest-seq-{session}.pkl"] if process_individual else [])
    if not all(op.exists(out_dir / fname) for fname in seq_fnames) or overwrite:
        seq_epochs = mne.read_epochs(rest_dir / f'rest-seq-{session}-epo.fif', verbose=verbose).crop(0, 4)
        check_channels(seq_epochs, train_chs, f'rest-seq-{session}-epo.fif')
        seq_bad = epochs_bad_mask(seq_epochs) # (n_breaks, n_times), samples in OSL bad segments
        seq_rest = seq_epochs.get_data()
        del seq_epochs
        seq_rest, _ = artifact_to_zero_epochs(seq_rest)
        seq_rest = scale_samples(seq_rest, best) # all the breaks scaled together for scaler = 'scalefunc'
        seq_rest_seq = []
        all_preds = list()
        for irest, rest in enumerate(seq_rest):
            print(f"Processing sequence break {irest + 1}/{len(seq_rest)}...")
            preds_array = predict_rest(label_pipelines, rest)
            preds_array = preds_array.T # positive class predictions, (n_labels, n_times)
            preds_array[:, seq_bad[irest]] = np.nan # left out of the regressions of compute_1step_alpha
            all_preds.append(preds_array)
            if process_individual:
                # fwd_seq, bkw_seq = tdlm.compute_1step(preds_array.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
                fwd_seq, bkw_seq = compute_1step_alpha(preds_array.T, T_true, alpha_period=alpha['inter'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
                seq_rest_seq.append((fwd_seq, bkw_seq))
                del fwd_seq, bkw_seq
            del preds_array
        if process_individual:
            with open(out_dir / f"rest-seq-{session}.pkl", 'wb') as f:
                pickle.dump(seq_rest_seq, f)
            # probas of every break, as analysed in the loop above
            save_probas(out_dir / f"rest-seq-{session}-probas.npz", np.stack(all_preds).transpose(0, 2, 1), T_true, seq_rest_seq[0][0], alpha['inter']) # shape: (n_breaks, n_times, n_labels)
        # concatenate predictions across sequence breaks
        all_preds = np.concatenate(all_preds[:49], axis=-1)
        # fwd_seq, bkw_seq = tdlm.compute_1step(all_preds.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
        fwd_seq, bkw_seq = compute_1step_alpha(all_preds.T, T_true, alpha_period=alpha['inter'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
        with open(out_dir / f"cont-rest-seq-{session}.pkl", 'wb') as f:
            pickle.dump((fwd_seq, bkw_seq), f)
        # probas of the concatenated breaks, as analysed above
        save_probas(out_dir / f"cont-rest-seq-{session}-probas.npz", all_preds.T, T_true, fwd_seq, alpha['inter'])
    else:
        print("Sequence breaks data already processed.")

    if process_random:
        # random breaks
        rdm_fnames = [f"cont-rest-rdm-{session}.pkl"] + ([f"rest-rdm-{session}.pkl"] if process_individual else [])
        if not all(op.exists(out_dir / fname) for fname in rdm_fnames) or overwrite:
            rdm_epochs = mne.read_epochs(rest_dir / f'rest-rdm-{session}-epo.fif', verbose=verbose).crop(0, None)
            check_channels(rdm_epochs, train_chs, f'rest-rdm-{session}-epo.fif')
            rdm_bad = epochs_bad_mask(rdm_epochs) # (n_breaks, n_times), samples in OSL bad segments
            rdm_rest = rdm_epochs.get_data()
            del rdm_epochs
            rdm_rest, _ = artifact_to_zero_epochs(rdm_rest)
            rdm_rest = scale_samples(rdm_rest, best) # all the breaks scaled together for scaler = 'scalefunc'
            rdm_rest_rdm = []
            all_preds = list()
            for irest, rest in enumerate(rdm_rest):
                print(f"Processing random break {irest + 1}/{len(rdm_rest)}...")
                preds_array = predict_rest(label_pipelines, rest)
                preds_array = preds_array.T # positive class predictions, (n_labels, n_times)
                preds_array[:, rdm_bad[irest]] = np.nan # left out of the regressions of compute_1step_alpha
                all_preds.append(preds_array)
                if process_individual:
                    # fwd_rdm, bkw_rdm = tdlm.compute_1step(preds_array.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
                    fwd_rdm, bkw_rdm = compute_1step_alpha(preds_array.T, T_true, alpha_period=alpha['inter'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
                    rdm_rest_rdm.append((fwd_rdm, bkw_rdm))
                    del fwd_rdm, bkw_rdm
                del preds_array
            if process_individual:
                with open(out_dir / f"rest-rdm-{session}.pkl", 'wb') as f:
                    pickle.dump(rdm_rest_rdm, f)
                # probas of every break, as analysed in the loop above
                save_probas(out_dir / f"rest-rdm-{session}-probas.npz", np.stack(all_preds).transpose(0, 2, 1), T_true, rdm_rest_rdm[0][0], alpha['inter']) # shape: (n_breaks, n_times, n_labels)
            # concatenate predictions across random breaks
            all_preds = np.concatenate(all_preds[:49], axis=-1) # shape: (n_labels, n_times)
            # fwd_rdm, bkw_rdm = tdlm.compute_1step(all_preds.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            fwd_rdm, bkw_rdm = compute_1step_alpha(all_preds.T, T_true, alpha_period=alpha['inter'], max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            with open(out_dir / f"cont-rest-rdm-{session}.pkl", 'wb') as f:
                pickle.dump((fwd_rdm, bkw_rdm), f)
            # probas of the concatenated breaks, as analysed above
            save_probas(out_dir / f"cont-rest-rdm-{session}-probas.npz", all_preds.T, T_true, fwd_rdm, alpha['inter'])
        else:
            print("Random breaks data already processed.")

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
