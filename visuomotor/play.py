"""TDLM on the play data (Fig. 2b): one classifier per stimulus, trained on the random blocks at the peak decoding time
point (0-200 ms) with the best grid search parameters (parameter_sweep/params.py), applied to the play data of
cut_and_reorder.py.
"""
import os
import sys
import mne
from mne.decoding import SlidingEstimator
import matplotlib.pyplot as plt
import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from mne.decoding import cross_val_multiscore
from sklearn.model_selection import StratifiedKFold
import tdlm
import pickle

from config import BIDS, SESS, SUBJS
from parameter_sweep.params import alpha_to_npz, get_alpha_period, get_best_params
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensure_dir, ensured
from utils import make_l1_pipeline, scale_samples, transition_matrix

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True

random_state = 42
max_lag = 50
N_SHUF = 120 # all 5! orderings of the states: row 0 is the real one, the 119 others the permutation null
# N_SHUF = 1000 # not possible to do 10000 permutations for every subject, because the number of unique permutations of 5 states is only 120
jobs = -1
l1_lambda = 0.003 # only for the search of the peak decoding time point, as in grid_search.py
seq_train = False # to train on sequence blocks

data_type = 'preprocessed_for_tdlm'
out_data_type = 'play' if not seq_train else 'play_seq_trained'

# test
subject = subjects[1]
session = sessions[0]

# classifiers and alpha control: the best combination of the grid search (lambda, class weight, scaler, alpha)
# the training time point is still the peak decoding one of each subject
best = get_best_params(sessions[0])

out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / 'data')
fig_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / 'figures')

def get_preds(X, y, null_data, rest_data, best_time):
    ''' Trains a model to decode data, with the best grid search parameters, and predict on rest data. Also adds null data as class 0.
    For scaler = 'scalefunc' the training samples and the null samples are each scaled on their own by scale_samples(),
    rest_data is expected to be scaled already.'''
    Xt = scale_samples(X[:, :, best_time], best)
    null_data = scale_samples(null_data, best)
    X_enhanced = np.concatenate([Xt, null_data], axis=0)
    y_enhanced = np.concatenate([y, np.array([0]*null_data.shape[0])], axis=0)
    pipeline = make_l1_pipeline(len(y_enhanced), best['l1_lambda'], best['class_weight'], best['scaler'])
    pipeline.fit(X_enhanced, y_enhanced)
    predictions = pipeline.predict_proba(rest_data.T)  # shape (n_times, n_classes)
    return predictions

def process_subject(subject, jobs, verbose):

    raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)

    # per-subject generator, same as replay.py and grid_search.py, so the null draws of session 01 are those of the grid search
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    for session in sessions:

        raws_og = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
        events_og = np.load(raw_dir / f"orig-rdm-{session}-events.npy", allow_pickle=False) if not seq_train \
            else np.load(raw_dir / f"orig-seq-{session}-events.npy", allow_pickle=False)
        
        picks = mne.pick_types(raws_og.info, meg=True, ref_meg=False, exclude='bads')
        epochs_og = mne.Epochs(raws_og, events_og, event_id=None, tmin=-0.1, tmax=0.6, baseline=None, preload=True, picks=picks, verbose=verbose) # random

        # reordered data
        reordered_raw = mne.io.read_raw_fif(raw_dir / f"reordered-{session}-raw.fif", preload=True, verbose=verbose)
        reord_events = np.load(raw_dir / f"reordered-{session}-events.npy", allow_pickle=False)
        picks = mne.pick_types(reordered_raw.info, meg=True, ref_meg=False, exclude='bads')
        epochs_reord = mne.Epochs(reordered_raw, reord_events, event_id=None, tmin=-1, tmax=1, baseline=None, preload=True, picks=picks, verbose=verbose)
        # epochs_reord.average().plot()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

        X = epochs_og.get_data()
        y = epochs_og.events[:, 2] % 10
        # C from the size of a training fold
        n_train = len(y) - len(y) // skf.get_n_splits()
        # one-vs-rest over the 5 labels to find the best time point, like the per-label decoders below
        clf = SlidingEstimator(OneVsRestClassifier(make_l1_pipeline(n_train, l1_lambda)), n_jobs=jobs, verbose=verbose)
        scores = cross_val_multiscore(clf, X, y, cv=skf, verbose=verbose)
        times = epochs_og.times
        mean_scores = np.mean(scores, axis=0)
        fig, ax = plt.subplots()
        ax.plot(times, mean_scores)
        ax.axvline(0, color='k', linestyle='--')
        ax.axhline(0.2, color='k', linestyle='--')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Classification Accuracy')
        valid_times = np.where((times > 0) & (times <= 0.2))[0]
        best_time = valid_times[np.argmax(mean_scores[valid_times])]
        ax.axvline(times[best_time], color='red', linestyle='--', label='Best Time')
        ax.legend()
        ensure_dir(fig_dir / "best_time")
        plt.savefig(fig_dir / "best_time" / f'{subject}_{session}.png')
        plt.close()

        # resting null data
        # resting_fname = RESULTS_DIR / 'preprocessed' / "for_tdlm" / 'meg' / subject / f'resting_state_{session}_01.fif' if (subject != 'sub-02' and session != '01') \
        #     else RESULTS_DIR / 'preprocessed' / "for_tdlm" / 'meg' / subject / 'resting_state_02_01.fif'
        # resting_state = mne.io.read_raw_fif(resting_fname, verbose=verbose)
        # resting_null = mne.make_fixed_length_epochs(resting_state, duration=0.25, preload=False, verbose=verbose).get_data()
        # rand_idx = rng.integers(0, resting_null.shape[-1], size=resting_null.shape[0])
        # resting_null = resting_null[np.arange(resting_null.shape[0]), :, rand_idx]
        # print(f'Resting state null data shape: {resting_null.shape}')

        # active null data
        active_null = epochs_og.copy().crop(tmax=0).get_data()
        rand_idx = rng.integers(0, active_null.shape[-1], size=active_null.shape[0])
        active_null = active_null[np.arange(active_null.shape[0]), :, rand_idx]
        print(f'Active null data shape: {active_null.shape}')

        # concatenate null data = resting + active
        # null_data = np.concatenate([resting_null, active_null], axis=0)
        null_data = active_null.copy()
        print(f'Null data shape: {null_data.shape}')

        labels = [1, 2, 3, 4, 5]

        play_data = scale_samples(reordered_raw.copy().get_data(picks=picks), best) # scaled on its own for scaler = 'scalefunc'
        Xtrain = epochs_og.get_data()
        ytrain = epochs_og.events[:, 2] % 10

        preds_array = np.zeros((len(labels), play_data.shape[1], 2))  # (n_labels, n_times, n_classes)
        for j, label in enumerate(labels):
            y_binary = (ytrain == label).astype(int)
            preds_array[j] = get_preds(Xtrain, y_binary, null_data, play_data, best_time)
        preds_array = preds_array[:, :, 1]

        sequence = (epochs_reord.events[:, 2] % 10 ) - 1
        T_true = transition_matrix(sequence, n_states=5)

        ensure_dir(fig_dir / "proba_matrix")
        fig, ax = plt.subplots()
        ax.imshow(T_true, cmap='viridis')
        ax.set_xticks(range(5), labels=range(1, 6))
        ax.set_yticks(range(5), labels=range(1, 6))
        for i in range(T_true.shape[0]):
            for j in range(T_true.shape[1]):
                color = 'black' if T_true[i, j] > 0.8 else 'white'
                ax.text(j, i, f'{T_true[i, j]:.2f}', ha='center', va='center', color=color)
        ax.set_title('True Transition Matrix')
        plt.colorbar(ax.imshow(T_true, cmap='viridis'))
        plt.savefig(fig_dir / "proba_matrix" / f'{subject}_{session}.png')
        plt.close()

        # play_seq_fwd, play_seq_bkw = tdlm.compute_1step(preds_array.T, T_true, max_lag=max_lag, alpha_freq=alpha_freq, rng=random_state, n_shuf=N_SHUF)
        # alpha period in samples ('custom' and 'period' are both the pre-task IAF for play, see params.py)
        alpha_period = get_alpha_period(best['alpha'], subject, session, 'play')
        play_seq_fwd, play_seq_bkw = compute_1step_alpha(preds_array.T, T_true, max_lag=max_lag, alpha_period=alpha_period, rng=random_state, n_shuf=N_SHUF)

        play_reordered_dir = "play_reordered_proba"
        ensure_dir(fig_dir / play_reordered_dir)
        _, ax = plt.subplots()
        tdlm.plotting.plot_sequenceness(play_seq_fwd, play_seq_bkw, ax=ax, plotmax=True, plot95=True)
        plt.savefig(fig_dir / play_reordered_dir / f'{subject}_{session}.png')
        plt.close()

        with open(out_dir / f'{subject}-{session}_play_seq_fwd.pkl', 'wb') as f:
            pickle.dump(play_seq_fwd, f)
        with open(out_dir / f'{subject}-{session}_play_seq_bkw.pkl', 'wb') as f:
            pickle.dump(play_seq_bkw, f)
        # inputs of the circular-shift null in stats_circular.py
        np.savez(out_dir / f'{subject}-{session}_play_probas.npz', probas=preds_array.T, tf=T_true,
                 max_lag=max_lag, alpha_freq=alpha_to_npz(alpha_period)) # NaN for no alpha control, read back with params.alpha_from_npz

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
