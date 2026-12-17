import os.path as op

import mne
import numpy as np

from config import (ch_type, epochs_specific_tmin, load_params, path_preprocessed, reordered_sequence,
                    run_participants, run_reordered)
from replay_common.preprocessing import overlaps_bad, reorder
from utils import predict_probas, read_events, reordered_folds, scale_samples, train_ovr_classifiers

# Reordered localizer: the held-out trials of each fold are put in the order of the learned sequences, and the
# classifiers trained on the other trials are applied to them. Saves the probabilities for 03_replay.py and the
# nulls. Run after 02_classifier_training.py, whose decoding time is used here. The trials are cut from the continuous
# localizer

if not run_reordered:
    raise SystemExit("The reordered localizer is not analysed (run_reordered in config.py)")

# parameters and output folders of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params()

tfix = P['tfix'] # time of the null samples, relative to the cue

specific_events_id = [11, 21, 31, 41, 51, 61, 71, 81]
cue_event_id = [10, 20, 30, 40, 50, 60, 70, 80]
reord_nsamples = 20 # samples of each reordered trial (200 ms at 100 Hz)
reord_shift = 10 # the reordered window starts reord_shift samples (100 ms) after the stimulus

verbose = 'error'
tpeaks = {}


def folds_from_raw(participant, tpeak, sequence):
    """Get the probabilities and training data of every fold, the reordered trials cut from the continuous localizer.

    Returns:
        The (n_times, n_states) probabilities of every fold and the training samples and reordered held-out data
        of every fold, for the dummy classifiers
    """
    raws = mne.io.read_raw_fif(op.join(path_preprocessed, f'{participant}_preprocessed_localizer_raws.fif'), preload=True, verbose=verbose)

    # Events found at the original sampling rate by 01_preprocessing.py, on the concatenated timeline
    loc_events = read_events(raws, path_preprocessed / f'{participant}_localizer-eve.fif')
    specific_events = mne.pick_events(loc_events, include=specific_events_id)
    all_cue_events = mne.pick_events(loc_events, include=cue_event_id)

    cue_events = np.array([
        all_cue_events[(all_cue_events[:, 0] < event[0])
                       & (all_cue_events[:, 2] == event[2] - 1)][-1]
        for event in specific_events])

    # check that the number of specific events is equal to the number of cue events
    assert len(cue_events) == len(specific_events)
    assert len(np.unique(cue_events[:, 0])) == len(cue_events)
    assert np.all(cue_events[:, 0] < specific_events[:, 0])

    if P['bad_segments'] is not None:
        # trials whose stimulus epoch (which contains the reordered window) or cue epoch overlaps a BAD_ annotation
        # are left out before the folds: mne.Epochs drops them from training, so they leave the test data too
        bad_trials = overlaps_bad(raws, specific_events, epochs_specific_tmin, 0.6)
        bad_trials |= overlaps_bad(raws, cue_events, -0.4, 0.0)
        print(f"{participant}: {bad_trials.sum()}/{len(bad_trials)} trials in bad segments left out")
        specific_events, cue_events = specific_events[~bad_trials], cue_events[~bad_trials]

    ## ---- collect the probabilities of every held-out reordered fold ----
    probas = []          # one-vs-rest classifiers, with the fixation null class
    seq_offset = 0  # position in the deterministic sequence, carried across folds
    fold_data = {}  # training samples and reordered held-out data of every fold, for the dummy classifiers

    for fold, (train_index, test_index) in enumerate(reordered_folds(specific_events[:, 2])):
        specific_events_train = specific_events[train_index]
        specific_events_test = specific_events[test_index]
        cue_events_train = cue_events[train_index]

        rdm_events = specific_events_test.copy()
        rdm_events[:, 2] //= 10
        # Target order: the deterministic sequence, continued from where the
        # previous fold stopped so that it stays unbroken once folds are concatenated
        seq_events = rdm_events.copy()
        seq_events[:, 2] = np.take(sequence, np.arange(seq_offset, seq_offset + len(seq_events)), mode='wrap')
        rdm_events[:, 0] += reord_shift

        reordered_raw, _, reord_events = reorder(rdm_events, seq_events, raws, dur=0, nsamples=reord_nsamples)
        # reorder stops early when a label runs out: advance by what it used
        seq_offset += len(reord_events)

        # Now train on the remaining train part of the raw
        epochs_specific_train = mne.Epochs(raws, specific_events_train, event_id=specific_events_id, tmin=epochs_specific_tmin, tmax=0.6, baseline=None, on_missing='ignore', preload=True, event_repeated='drop', verbose=verbose)
        epochs_specific_train = epochs_specific_train.pick(picks=ch_type, exclude='bads')
        # null samples: one per cue, before its image
        epochs_null_train = mne.Epochs(raws, cue_events_train, event_id=cue_event_id, tmin=-0.4, tmax=0.0, baseline=None, on_missing='ignore', preload=True, event_repeated='drop', verbose=verbose)
        epochs_null_train = epochs_null_train.pick(picks=ch_type, exclude='bads')

        # Get data and labels, scaled with P['scaler'] = 'scalefunc' as in 02_classifier_training.py
        X_specific = scale_samples(epochs_specific_train.get_data(tmin=tpeak, tmax=tpeak+1/100, copy=False)[:,:,0], P)
        X_fixation = scale_samples(epochs_null_train.get_data(tmin=tfix, tmax=tfix+1/100, copy=False)[:,:,0], P)
        y_specific = epochs_specific_train.events[:, 2]//10

        classifiers = train_ovr_classifiers(X_specific, y_specific, X_fixation, P)

        # Predict on reordered held out data, one column per state (sorted)
        X_reord = scale_samples(reordered_raw.copy().pick(picks=ch_type, exclude='bads').get_data().T, P)
        proba = predict_probas(classifiers, X_reord)
        print(participant, f"fold {fold}: probability matrix shape {proba.shape}")  # (n_times, n_classes)
        probas.append(proba)
        fold_data.update({f'X_specific_{fold}': X_specific, f'y_specific_{fold}': y_specific,
                          f'X_fixation_{fold}': X_fixation, f'X_reord_{fold}': X_reord})

    return probas, fold_data


for participant in run_participants:

    # Decoding time of the rest classifiers (tpeak parameter), so that the rest and the reordered localizer are decoded at the same time
    with np.load(path_stats / f'{participant}_rest_train.npz') as data:
        tpeak = float(data['tpeak'])
    if P['tpeak'] != 'group' and not np.isclose(tpeak, P['tpeak']):
        raise RuntimeError(f"{participant}_rest_train.npz was trained at {tpeak*1000:.0f} ms, not P['tpeak']: rerun 02_classifier_training.py")
    tpeaks[participant] = tpeak
    print(f'{participant}: decoding time {tpeak*1000:.0f} ms')

    probas, fold_data = folds_from_raw(participant, tpeak, reordered_sequence(participant))

    # what the real classifiers were trained and tested on, so tdlm_dummy_clf.py refits them on shuffled labels
    np.savez(path_stats / f'{participant}_play_folds.npz', n_folds=len(probas), **fold_data)
    # held-out probabilities of all folds concatenated, for 03_replay.py and 04b_null_circular_shift.py, which run
    # TDLM on the whole stream ('concat') and on each fold, then average ('avg'; fold_lengths splits the folds back).
    # Every event lasts exactly 200 ms with no gap, so the concatenated stream keeps a constant event spacing
    np.savez(path_stats / f'{participant}_probas_reordered.npz', probas=np.concatenate(probas, axis=0),
             fold_lengths=[len(proba) for proba in probas], tpeak=tpeak)

print('\nDecoding time per participant:', {k: f'{v*1000:.0f} ms' for k, v in tpeaks.items()})
