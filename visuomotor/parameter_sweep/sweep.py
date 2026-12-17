"""Sweep of one parameter at a time around the best grid search combination (Fig. 4), on the play data and the rest.
"""
from pathlib import Path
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of visuomotor/
from config import BIDS, SEQ_LABELS, SESS, SUBJS
from params import get_alpha_period, get_best_params, grid, ref
from replay_common.preprocessing import artifact_to_zero, artifact_to_zero_epochs, bad_mask
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensured
from utils import check_channels, epochs_bad_mask, fit_label_pipeline, make_l1_pipeline, predict_rest, transition_matrix

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True
overwrite = True
permute = True # also the state permutations of compute_1step (the permutation null), plotted by plot_sweep.py with permute = True

random_state = 42
max_lag = 50
N_SHUF = 120 # all 5! orderings of the states: row 0 is the real one, the 119 others the permutation null
jobs = -1

session = sessions[0] # only session 01 for now

data_type = 'preprocessed_for_tdlm'

# starting point of the sweep: the best grid search combination (lambda, class weight, scaler, alpha), as in
# replay.py and play.py, with the peak decoding time point of each subject as training time (ref['train_time'] = 'best')
# every value of a parameter is tested with the other parameters at these values
center = {**ref, **get_best_params(session)}
print(f"Sweep around: {center}")

def get_best_time(subject, X, y, times, jobs, verbose):
    ''' Peak decoding time point between 0 and 200 ms, as in replay.py (its scores are reused if they are there).'''
    scores_fname = BIDS / 'derivatives' / 'replay' / 'tdlm' / 'replay' / subject / 'data' / f'mean_scores_{session}.npy'
    if op.exists(scores_fname):
        mean_scores = np.load(scores_fname)
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        # C from the size of a training fold
        n_train = len(y) - len(y) // skf.get_n_splits()
        clf = SlidingEstimator(OneVsRestClassifier(make_l1_pipeline(n_train, ref['l1_lambda'])), n_jobs=jobs, verbose=verbose)
        scores = cross_val_multiscore(clf, X, y, cv=skf, verbose=verbose)
        mean_scores = np.mean(scores, axis=0)
    valid_times = np.where((times > 0) & (times <= 0.2))[0]
    return valid_times[np.argmax(mean_scores[valid_times])]

def process_subject(subject, jobs, verbose):

    out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep' / subject / 'data')
    if op.exists(out_dir / f'sweep-{session}.pkl') and not overwrite:
        print("Sweep already processed.")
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

    def get_train_idx(train_time):
        ''' Index of a training time point, in ms or 'best' for the peak decoding one.'''
        if train_time == 'best':
            return get_best_time(subject, Xtrain, ytrain, times, jobs, verbose)
        return np.argmin(np.abs(times - train_time / 1000))

    # active null data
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

    # data of every period (rests and play), (n_channels, n_times), loaded once and reused for every value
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

    # results[param][value][period] = (fwd, bkw), each (n_perms, n_lags); without permute only row 0, the real transition matrix
    # every value of a parameter is tested with the other parameters at their best grid search values (center)
    results = {param: dict() for param in grid}
    all_preds = dict() # decoded probabilities per classifier parameters, as they don't depend on the alpha correction
    for param, values in grid.items():
        for value in values:
            params = {**center, param: value}
            train_time, l1_lambda, alpha = params['train_time'], params['l1_lambda'], params['alpha']
            class_weight, scaler = params['class_weight'], params['scaler']
            clf_params = (train_time, l1_lambda, class_weight, scaler)
            print(f"Processing {param} = {value}...")
            if clf_params not in all_preds:
                train_idx = get_train_idx(train_time)
                print(f"Training time point: {times[train_idx] * 1000:.0f} ms")
                label_pipelines = [fit_label_pipeline(Xtrain, ytrain, null_data, train_idx, label, l1_lambda, class_weight, scaler) for label in labels]
                all_preds[clf_params] = dict()
                for period, rest in rest_data.items():
                    # each rest period scaled on its own for scaler = 'scalefunc' (as scale_samples), by the 95th percentile
                    # of its good samples only, so that the bad segments do not set it
                    if params['scaler'] == 'scalefunc':
                        rest = rest / np.percentile(np.abs(rest[:, ~rest_bad[period]]), 95)
                    preds = predict_rest(label_pipelines, rest)
                    preds[rest_bad[period]] = np.nan
                    all_preds[clf_params][period] = preds
                del label_pipelines
            results[param][value] = dict()
            for period, preds_array in all_preds[clf_params].items():
                # for 'custom' the IAF of the pre-task rest for every period, for 'period' the IAF of each period
                alpha_period = get_alpha_period(alpha, subject, session, period)
                fwd, bkw = compute_1step_alpha(preds_array, tfs[period], alpha_period=alpha_period, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF if permute else 0)
                results[param][value][period] = (fwd, bkw)
            gc.collect()

    with open(out_dir / f'sweep-{session}.pkl', 'wb') as f:
        pickle.dump(results, f)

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
    jobs = 10
    for subject in subjects:
        process_subject(subject, jobs, verbose)
