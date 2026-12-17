"""Parameter sweep of the sequenceness: each parameter of params.py is varied alone, the others kept at the values of
the analysis (PARAMS, see config.py) or params.reference.
- rest: classifiers trained on the localizer epochs of 01_preprocessing.py, as in 02_classifier_training.py, and
  applied to the pre and post task rest, cropped and cleaned as in 02_classifier_training.py
- reordered localizer: classifiers refitted in every fold of 02b_reordering.py and applied to its held-out trials,
  put in the order of the learned sequences
One <participant>_sweep.pkl per participant in <path_stats>/params_sweep, read by plot_sweep.py.

Locally: python params_sweep/sweep.py (all participants, or those of TDLM_SUBJS)
Cluster: sbatch liu/slurm/parameter_sweep.sbatch (one SLURM array task per participant)
"""
import gc
import os
import os.path as op
import pickle
import sys
from pathlib import Path

import mne
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import (ch_type, epochs_specific_tmin, load_params, participants, path_epochs, path_preprocessed,
                    reordered_sequence, reordered_transitions, rest_periods, rest_recordings, rest_transitions,
                    run_participants, run_reordered)
from replay_common.preprocessing import bad_mask, overlaps_bad
from replay_common.tdlm import compute_1step_alpha
from utils import (crop_rest, predict_probas, read_events, rest_bad_segments, rest_mad, reorder_windows,
                   reordered_folds, scale_samples, select_null_cues, train_ovr_classifiers)
from params import grid, reference, sweep_folder

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

# parameters and stats folder of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params()
ref = reference(P)
path_sweep = path_stats / sweep_folder()
path_sweep.mkdir(exist_ok=True)

verbose = 'error'
overwrite = True
permute = True # also the state permutations of compute_1step (the permutation null), plotted by plot_sweep.py with permute = True
sweep_reordered = True # also the reordered localizer (with run_reordered), else the rest only

random_state = 42
tfix = P['tfix'] # time of the null samples, relative to the cue

# events and reordering, as in 02b_reordering.py
specific_events_id = [11, 21, 31, 41, 51, 61, 71, 81]
cue_event_id = [10, 20, 30, 40, 50, 60, 70, 80]
reord_nsamples = 20 # samples of each reordered trial
reord_shift = 10 # samples between the stimulus and the start of its reordered trial


def at_time(X, times, t):
    """Get the samples of the epochs X (n_epochs, n_channels, n_times) at the time point closest to t (s)."""
    return X[:, :, np.argmin(np.abs(times - t))]


def load_localizer(participant):
    """Get the training data of the rest classifiers, from the localizer epochs of 01_preprocessing.py.

    Returns:
        X (n_epochs, n_channels, n_times), y, times, the null samples at tfix and the channel names
    """
    epochs_specific = mne.read_epochs(op.join(path_epochs, f'{participant}_epochs_specific-epo.fif'), verbose=verbose)
    epochs_specific = epochs_specific.pick(picks=ch_type, exclude='bads')
    # null samples: one per cue, before its image
    epochs_null = mne.read_epochs(op.join(path_epochs, f'{participant}_epochs_fixation-epo.fif'), verbose=verbose)
    loc_events = read_events(None, path_preprocessed / f'{participant}_localizer-eve.fif')
    epochs_null = select_null_cues(epochs_null, P, participant, loc_events).pick(picks=ch_type, exclude='bads')
    X_null = epochs_null.get_data(tmin=tfix, tmax=tfix + 1/100, copy=False)[:, :, 0]
    return (epochs_specific.get_data(), epochs_specific.events[:, 2] // 10, epochs_specific.times, X_null,
            epochs_specific.ch_names)


def load_rest(participant, recording, ch_names):
    """Get the rest data (n_channels, n_times) cleaned as in 02_classifier_training.py and its bad samples (n_times,).

    The data are not scaled yet: decode scales them with the scaler of each set of classifier parameters.
    """
    fname = path_preprocessed / f'{participant}_preprocessed_{recording}_raw.fif'
    raw = mne.io.read_raw_fif(fname, preload=True, verbose=verbose)
    events = read_events(raw, path_preprocessed / f'{participant}_{recording}-eve.fif')
    raw = crop_rest(raw, events, rest_recordings[recording])
    bad = bad_mask(raw)
    raw.pick(picks=ch_type, exclude='bads')
    # the classifiers are applied channel by channel
    assert raw.ch_names == ch_names, f'{fname.name}: channels differ from the localizer'
    return rest_mad(raw.get_data(), P, f'{participant} {recording}'), bad


def reorder_fold(X_raw, first_samp, test_events, sequence, seq_offset):
    """Put the held-out trials of a fold in the order of sequence, continued from position seq_offset.

    Each trial is the window of reord_nsamples starting reord_shift samples after its stimulus, as in reorder() of
    02b_reordering.py.

    Returns:
        The reordered data (n_channels, n_times) and the number of trials in it
    """
    onsets = test_events[:, 0] + reord_shift - first_samp
    windows = [X_raw[:, onset:onset + reord_nsamples] for onset in onsets]
    return reorder_windows(windows, test_events[:, 2] // 10, sequence, seq_offset)


def load_folds(participant, P_data):
    """Get the training data and the reordered held-out data of every fold of 02b_reordering.py, with
    P_data['bad_segments'].

    The trials are cut from the continuous localizer. No fold without run_reordered or sweep_reordered.

    Returns:
        One tuple per fold: X (n_epochs, n_channels, n_times), y, times, the null samples at tfix and the
        reordered data (n_times, n_channels)
    """
    if not (run_reordered and sweep_reordered):
        return []
    sequence = reordered_sequence(participant)
    raws = mne.io.read_raw_fif(op.join(path_preprocessed, f'{participant}_preprocessed_localizer_raws.fif'), preload=True, verbose=verbose)
    loc_events = read_events(raws, path_preprocessed / f'{participant}_localizer-eve.fif')
    specific_events = mne.pick_events(loc_events, include=specific_events_id)
    all_cue_events = mne.pick_events(loc_events, include=cue_event_id)
    cue_events = np.array([all_cue_events[(all_cue_events[:, 0] < event[0]) & (all_cue_events[:, 2] == event[2] - 1)][-1]
                           for event in specific_events])

    if P_data['bad_segments'] is not None:
        # trials overlapping a BAD_ annotation, left out of training and test as in 02b_reordering.py
        bad_trials = overlaps_bad(raws, specific_events, epochs_specific_tmin, 0.6)
        bad_trials |= overlaps_bad(raws, cue_events, -0.4, 0.0)
        specific_events, cue_events = specific_events[~bad_trials], cue_events[~bad_trials]

    X_raw = raws.copy().pick(picks=ch_type, exclude='bads').get_data()

    folds = []
    seq_offset = 0 # position in the sequence, carried across folds
    for train_index, test_index in reordered_folds(specific_events[:, 2]):
        X_reord, n_trials = reorder_fold(X_raw, raws.first_samp, specific_events[test_index], sequence, seq_offset)
        seq_offset += n_trials
        epochs_train = mne.Epochs(raws, specific_events[train_index], event_id=specific_events_id, tmin=epochs_specific_tmin, tmax=0.6, baseline=None, on_missing='ignore', preload=True, event_repeated='drop', verbose=verbose)
        epochs_train = epochs_train.pick(picks=ch_type, exclude='bads')
        epochs_null = mne.Epochs(raws, cue_events[train_index], event_id=cue_event_id, tmin=-0.4, tmax=0.0, baseline=None, on_missing='ignore', preload=True, event_repeated='drop', verbose=verbose)
        epochs_null = epochs_null.pick(picks=ch_type, exclude='bads')
        X_null = epochs_null.get_data(tmin=tfix, tmax=tfix + 1/100, copy=False)[:, :, 0]
        folds.append((epochs_train.get_data(), epochs_train.events[:, 2] // 10, epochs_train.times, X_null,
                      X_reord.T))
    return folds


def decode(train_time, l1_lambda, class_weight, scaler, solver, P_data, localizer, rests, folds):
    """Get the probabilities of every period with one set of classifier parameters, train_time in s, the bad segments
    of the rest handled with P_data['bad_segments'].

    Returns:
        {rest recording: (n_times, n_states)}, and under 'reordered' the list of the (n_times, n_states) of every fold
    """
    P_clf = {**P_data, 'l1_lambda': l1_lambda, 'class_weight': class_weight, 'scaler': scaler, 'solver': solver}
    X, y, times, X_null = localizer
    # scaled with scaler = 'scalefunc', each data set on its own, as in 02_classifier_training.py
    classifiers = train_ovr_classifiers(scale_samples(at_time(X, times, train_time), P_clf), y,
                                        scale_samples(X_null, P_clf), P_clf)
    probas = {recording: rest_bad_segments(predict_probas(classifiers, scale_samples(X_rest, P_clf).T), bad, P_clf)
              for recording, (X_rest, bad) in rests.items()}
    probas['reordered'] = []
    for X, y, times, X_null, X_reord in folds:
        classifiers = train_ovr_classifiers(scale_samples(at_time(X, times, train_time), P_clf), y,
                                            scale_samples(X_null, P_clf), P_clf)
        probas['reordered'].append(predict_probas(classifiers, scale_samples(X_reord, P_clf)))
    return probas


def mean_curves(curves):
    """Get the mean (fwd, bkw) of a list of (fwd, bkw)."""
    return tuple(np.mean([np.asarray(curve[i]) for curve in curves], axis=0) for i in range(2))


def sequenceness(probas, p, rest_tfs, tf):
    """Get (fwd, bkw) of every period, each (n_perms, n_lags), with the periods of 03_replay.py and the TDLM parameters
    of p (alpha_corr, permutations).

    '<period>_rest' is the mean of the analyses of a rest period (rest_periods of config.py), 'folds' the TDLM of each
    fold of the reordered localizer averaged across folds, 'concat' the TDLM of the folds concatenated, both left out
    without folds. alpha_corr True or False controls for alpha with the period P['alpha_freq'] in every period or in
    none; 'params' uses P['alpha_freq'] in the rest and P['reordered_alpha_freq'] in the reordered localizer.
    """
    if p['alpha_corr'] == 'params':
        alpha_rest, alpha_reord = P['alpha_freq'], P['reordered_alpha_freq']
    else:
        alpha_rest = alpha_reord = P['alpha_freq'] if p['alpha_corr'] else None
    n_shuf, max_true_trans = p['permutations']
    # a fixed rng gives the same state permutations for every value and period
    tdlm_kwargs = dict(n_shuf=n_shuf if permute else 0, max_lag=P['max_lag'], max_true_trans=max_true_trans,
                       rng=random_state)
    kwargs = dict(tdlm_kwargs, alpha_period=alpha_rest)
    kwargs_reord = dict(tdlm_kwargs, alpha_period=alpha_reord)
    out = {f'{period}_rest': mean_curves([compute_1step_alpha(probas[recording], rest_tfs[analysis], **kwargs)
                                          for analysis, recording in analyses.items()])
           for period, analyses in rest_periods.items()}
    if probas['reordered']:
        out['folds'] = mean_curves([compute_1step_alpha(proba, tf, **kwargs_reord) for proba in probas['reordered']])
        out['concat'] = compute_1step_alpha(np.concatenate(probas['reordered'], axis=0), tf, **kwargs_reord)
    return out


def data_params(p):
    """Get the parameters of p that change the data the classifiers are trained and tested on."""
    return p['bad_segments']


def clf_params(p):
    """Get the parameters of p that change the classifiers."""
    return p['train_time'], p['l1_lambda'], p['class_weight'], p['scaler'], p['solver']


def process_participant(participant, jobs):

    fname = path_sweep / f'{participant}_sweep.pkl'
    if op.exists(fname) and not overwrite:
        print(f"Sweep of {participant} already processed.")
        return

    # decoding time of the analysis, or the one of 02_classifier_training.py: train_time 'tpeak'
    if ref['train_time'] != 'tpeak':
        tpeak = None
    elif isinstance(P['tpeak'], (int, float)):
        tpeak = P['tpeak']
    else:
        fname_train = path_stats / f'{participant}_rest_train.npz'
        if not fname_train.exists():
            raise FileNotFoundError(f"{fname_train} not found: run 02_classifier_training.py first")
        with np.load(fname_train) as data:
            tpeak = float(data['tpeak'])
    if tpeak is not None:
        print(f'{participant}: decoding time {tpeak*1000:.0f} ms')

    # every value of a parameter is tested with the other parameters of the reference
    values_params = {(param, value): {**ref, param: value} for param, values in grid.items() for value in values}
    recordings = dict.fromkeys(recording for analyses in rest_periods.values() for recording in analyses.values())
    rest_tfs, tf = rest_transitions(participant), reordered_transitions(participant)

    # probabilities decoded once per data set and set of classifier parameters: they don't depend on the TDLM
    # parameters. One data set loaded at a time
    all_probas, rests = dict(), None
    for data_key in dict.fromkeys(map(data_params, values_params.values())):
        P_data = {**P, 'bad_segments': data_key}
        *localizer, ch_names = load_localizer(participant)
        if rests is None:
            # the rest data don't depend on the data set, its bad segments being handled in decode
            rests = {recording: load_rest(participant, recording, ch_names) for recording in recordings}
        folds = load_folds(participant, P_data)
        clf_keys = list(dict.fromkeys(clf_params(p) for p in values_params.values() if data_params(p) == data_key))
        print(f'{participant}: bad_segments {data_key}: {len(folds)} folds of the '
              f'reordered localizer, {len(clf_keys)} sets of classifier parameters...')
        probas = Parallel(n_jobs=jobs, verbose=10)(
            delayed(decode)(tpeak if train_time == 'tpeak' else train_time / 1000, l1_lambda, class_weight,
                            scaler, solver, P_data, localizer, rests, folds)
            for train_time, l1_lambda, class_weight, scaler, solver in clf_keys)
        all_probas.update({(data_key, clf_key): proba for clf_key, proba in zip(clf_keys, probas)})
        del localizer, folds, probas
        gc.collect()
    del rests

    # results[param][value][period] = (fwd, bkw), each (n_perms, n_lags); without permute only row 0, the real
    # transition matrix
    results = {param: dict() for param in grid}
    for (param, value), p in values_params.items():
        print(f"{participant}: TDLM of {param} = {value}...")
        results[param][value] = sequenceness(all_probas[(data_params(p), clf_params(p))], p, rest_tfs, tf)

    with open(fname, 'wb') as f:
        pickle.dump(results, f)


if __name__ == '__main__':
    if is_cluster:
        # the SLURM array index is a position in participants (config.py)
        try:
            participant = participants[int(os.getenv("SLURM_ARRAY_TASK_ID"))]
            jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        except (IndexError, ValueError, TypeError):
            print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
            sys.exit(1)
        # outside the try: errors raised during the analysis are not reported as a bad task ID
        process_participant(participant, jobs)
    else:
        for participant in run_participants:
            process_participant(participant, -1)
