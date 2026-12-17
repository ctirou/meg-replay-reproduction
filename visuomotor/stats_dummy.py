"""Dummy-classifier null of the rest and play sequenceness (Fig. 2b, c): N_PERMS_DUMMY classifiers trained on shuffled
labels, as in replay.py and play.py otherwise.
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
import gc
from joblib import Parallel, delayed
import os.path as op

from config import BIDS, SEQ_LABELS, SESS, SUBJS
from parameter_sweep.params import get_alpha_period, get_best_params
from replay_common.preprocessing import artifact_to_zero, artifact_to_zero_epochs, bad_mask
from replay_common.stats import save_null
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensured
from utils import (check_channels, epochs_bad_mask, fit_label_pipeline, make_l1_pipeline, n_breaks_used, predict_rest,
                   scale_samples, transition_matrix)

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = SUBJS
sessions = SESS
verbose = True
overwrite = True
N_PERMS_DUMMY = 1000
process_individual = False # also the old null of the individual breaks, averaged over breaks (dummy-rest-inter files)

random_state = 42
l1_lambda = 0.003 # only for the search of the peak decoding time point, as in replay.py
max_lag = 50
N_BREAKS = 49 # sequence breaks concatenated, as in replay.py
jobs = -1
seq_train = False # True for the classifiers trained on sequence blocks (replay.py and play.py with seq_train = True)
session = sessions[0] # use first session only for now

# classifiers and alpha control: the best combination of the grid search, as in replay.py and play.py
best = get_best_params(session)

# test
subject = subjects[1]

data_type = 'preprocessed_for_tdlm'

def decode(label_pipelines, rest, bad=None):
    ''' (n_labels, n_times) positive-class probabilities of one rest segment. bad: (n_times,) samples in OSL bad segments,
    set to NaN (left out of compute_1step_alpha), as in replay.py.'''
    preds = predict_rest(label_pipelines, rest).T
    if bad is not None:
        preds[:, bad] = np.nan
    return preds

def sequenceness(preds_array, T_true, alpha_period):
    ''' (fwd, bkw) sequenceness of (n_labels, n_times) probabilities with the real transition matrix, each of shape (max_lag + 1,).
    alpha_period: in samples, None for no alpha control.'''
    # n_shuf=0: only the real transition matrix (row 0), the state shuffles are not needed without de-biasing
    # fwd, bkw = tdlm.compute_1step(preds_array.T, T_true, alpha_freq=alpha_freq, max_lag=max_lag, rng=random_state, n_shuf=0)
    fwd, bkw = compute_1step_alpha(preds_array.T, T_true, alpha_period=alpha_period, max_lag=max_lag, rng=random_state, n_shuf=0)
    return np.asarray(fwd)[0], np.asarray(bkw)[0]

def run_dummy(seed, Xtrain, ytrain_orig, null_data, best_time, labels, T_true, rests, rest_bads, inter_rest, inter_bad, play,
              T_play, alpha, n_individual=None):
    ''' One dummy classifier: shuffle the training labels, fit, and decode every rest segment and the play data.
    rest_bads: (n_times,) bad samples of each of rests, inter_bad: (n_breaks, n_times) of the breaks (OSL bad segments).
    alpha: alpha period in samples of 'rests' (one per rest segment), 'inter' and 'play', as in replay.py and play.py.
    n_individual: if given, also the sequenceness of each of the first n_individual breaks on its own, averaged over breaks.'''
    ytrain = np.random.default_rng(seed).permutation(ytrain_orig)
    # fit one pipeline per label on the shuffled labels; reused for every rest segment below
    label_pipelines = [fit_label_pipeline(Xtrain, ytrain, null_data, best_time, label, best['l1_lambda'], best['class_weight'], best['scaler']) for label in labels]
    # sequence breaks: predictions of the first N_BREAKS breaks concatenated in time, as for the real curves in replay.py
    inter_preds = [decode(label_pipelines, rest, bad) for rest, bad in zip(inter_rest[:N_BREAKS], inter_bad[:N_BREAKS])]
    individual = None
    if n_individual is not None:
        each = [sequenceness(preds, T_true, alpha['inter']) for preds in inter_preds[:n_individual]]
        individual = tuple(np.nanmean([x[k] for x in each], axis=0) for k in range(2))
    return ([sequenceness(decode(label_pipelines, rest, bad), T_true, ap) for rest, bad, ap in zip(rests, rest_bads, alpha['rests'])],
            sequenceness(np.concatenate(inter_preds, axis=-1), T_true, alpha['inter']),
            sequenceness(decode(label_pipelines, play), T_play, alpha['play']),
            individual)

def shuffle_subject(subject, jobs, verbose):

    # per-subject generator, so null draws don't depend on which subjects ran before (local loop vs SLURM array)
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    rest_dir = BIDS / 'derivatives'/ 'preprocessed' / data_type / 'meg' / subject
    out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / ('replay' if not seq_train else 'replay_seq_trained') / subject / 'data')
    play_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / ('play' if not seq_train else 'play_seq_trained') / 'data')
    raw_dir = ensured(BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject)

    has_rest = not (subject == 'sub-02' and session == '01') # no resting data for sub-02 session 01
    fnames = [f'dummy-cont-rest-inter-{session}.pkl'] + ([f'dummy-rest-pre-{session}.pkl', f'dummy-rest-post-{session}.pkl'] if has_rest else []) \
        + ([f'dummy-rest-inter-{session}.pkl'] if process_individual else [])
    play_fname = play_dir / f'{subject}-{session}_play_dummy.pkl'
    if all(op.exists(out_dir / fname) for fname in fnames) and op.exists(play_fname) and not overwrite:
        print(f"Dummy classifiers for {subject} session {session} already processed.")
        return

    raws_og = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
    events_og = np.load(raw_dir / f"orig-rdm-{session}-events.npy", allow_pickle=False) if not seq_train \
        else np.load(raw_dir / f"orig-seq-{session}-events.npy", allow_pickle=False)
    picks = mne.pick_types(raws_og.info, meg=True, ref_meg=False, exclude='bads')
    train_chs = [raws_og.ch_names[i] for i in picks] # the rest data must have these channels, in this order
    epochs_og = mne.Epochs(raws_og, events_og, event_id=None, tmin=-0.1, tmax=0.6, baseline=None, preload=True, picks=picks, verbose=verbose)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # get peak decoding timepoint, on the true labels and with the same folds and classifier as in replay.py
    X = epochs_og.get_data()
    y = epochs_og.events[:, 2] % 10
    # C from the size of a training fold
    n_train = len(y) - len(y) // skf.get_n_splits()
    # one-vs-rest over the 5 labels to find the best time point, like the per-label decoders below
    clf = SlidingEstimator(OneVsRestClassifier(make_l1_pipeline(n_train, l1_lambda)), n_jobs=jobs, verbose=verbose)
    scores = cross_val_multiscore(clf, X, y, cv=skf, verbose=verbose)
    times = epochs_og.times
    mean_scores = np.mean(scores, axis=0)
    valid_times = np.where((times > 0) & (times <= 0.2))[0]
    best_time = valid_times[np.argmax(mean_scores[valid_times])]

    # active null data
    active_null = epochs_og.copy().crop(tmax=0).get_data()
    rand_idx = rng.integers(0, active_null.shape[-1], size=active_null.shape[0])
    active_null = active_null[np.arange(active_null.shape[0]), :, rand_idx]
    null_data = active_null.copy()
    print(f'Null data shape: {null_data.shape}')

    # get the transition matrix
    behav = pd.read_csv(BIDS / subject / f"ses-{session}" / "beh" / f"{subject}_ses-{session}_task-pSRT_beh.tsv", sep='\t')
    behav = behav[behav['trial_type'].isin(SEQ_LABELS)]
    seq_behav = np.array(behav.stimulus.to_list())
    T_true = transition_matrix(seq_behav - 1, n_states=5)

    labels = [1, 2, 3, 4, 5]

    Xtrain = epochs_og.get_data()
    ytrain_orig = epochs_og.events[:, 2] % 10

    del raws_og, epochs_og, X, y
    gc.collect()

    # rest data are loaded once and reused for every shuffle, artifacts zeroed as in replay.py
    # with the samples in OSL bad segments (rest_bads, inter_bad), whose probabilities are set to NaN as in replay.py
    rests, rest_bads = [], []
    if has_rest:
        for period in ['pre', 'post']:
            raw_rest = mne.io.read_raw(rest_dir / f'rest-{period}-{session}-raw.fif', verbose=verbose)
            check_channels(raw_rest, train_chs, f'rest-{period}-{session}-raw.fif')
            rests.append(scale_samples(artifact_to_zero(raw_rest.get_data())[0], best)) # each scaled on its own for scaler = 'scalefunc', as in replay.py
            rest_bads.append(bad_mask(raw_rest))
            del raw_rest
    inter_epochs = mne.read_epochs(rest_dir / f'rest-seq-{session}-epo.fif', verbose=verbose).crop(0, 4)
    check_channels(inter_epochs, train_chs, f'rest-seq-{session}-epo.fif')
    inter_bad = epochs_bad_mask(inter_epochs)
    inter_rest, _ = artifact_to_zero_epochs(inter_epochs.get_data())
    inter_rest = scale_samples(inter_rest, best) # all the breaks scaled together, as in replay.py
    del inter_epochs

    # play data: the reordered task recording, decoded with the transition matrix of its reordered sequence, as in play.py
    reordered_raw = mne.io.read_raw_fif(raw_dir / f"reordered-{session}-raw.fif", preload=True, verbose=verbose)
    reord_events = np.load(raw_dir / f"reordered-{session}-events.npy", allow_pickle=False)
    picks = mne.pick_types(reordered_raw.info, meg=True, ref_meg=False, exclude='bads')
    play = scale_samples(reordered_raw.get_data(picks=picks), best) # as in play.py
    T_play = transition_matrix((reord_events[:, 2] % 10) - 1, n_states=5)
    del reordered_raw

    # alpha period in samples of every segment, as in replay.py and play.py
    alpha = dict(rests=[get_alpha_period(best['alpha'], subject, session, period) for period in (['pre', 'post'] if has_rest else [])],
                 inter=get_alpha_period(best['alpha'], subject, session, 'inter'),
                 play=get_alpha_period(best['alpha'], subject, session, 'play'))
    print(f"Alpha periods (samples): {alpha}")

    # dummies run in parallel; each gets its own seed drawn from the subject generator, so results don't depend on n_jobs
    seeds = rng.integers(2**32, size=N_PERMS_DUMMY)
    print(f"{subject} session {session}: {N_PERMS_DUMMY} dummy classifiers...")
    results = Parallel(n_jobs=jobs, verbose=10 if verbose else 0)(
        delayed(run_dummy)(seed, Xtrain, ytrain_orig, null_data, best_time, labels, T_true, rests, rest_bads, inter_rest, inter_bad, play, T_play, alpha,
                           n_breaks_used(subject, session) if process_individual else None)
        for seed in seeds)
    pre_dummy_shuff = [res[0][0] for res in results] if has_rest else []
    post_dummy_shuff = [res[0][1] for res in results] if has_rest else []
    inter_dummy_shuff = [res[1] for res in results]
    play_dummy_shuff = [res[2] for res in results]
    individual_dummy_shuff = [res[3] for res in results]
    del results

    # {'fwd', 'bkw'}, each (n_dummy, max_lag + 1); sequence breaks concatenated
    if has_rest:
        save_null(out_dir / f'dummy-rest-pre-{session}.pkl', pre_dummy_shuff)
        save_null(out_dir / f'dummy-rest-post-{session}.pkl', post_dummy_shuff)
    save_null(out_dir / f'dummy-cont-rest-inter-{session}.pkl', inter_dummy_shuff)
    if process_individual:  # individual breaks, averaged over breaks
        save_null(out_dir / f'dummy-rest-inter-{session}.pkl', individual_dummy_shuff)
    # next to the real play curves
    save_null(play_fname, play_dummy_shuff)

    del Xtrain, null_data, rests, inter_rest, play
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
    shuffle_subject(subject, jobs, verbose)
else:
    jobs = -1
    for subject in subjects:
        shuffle_subject(subject, jobs, verbose)
