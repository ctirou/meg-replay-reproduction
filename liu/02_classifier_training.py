import os.path as op
import mne
import numpy as np
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (ch_type, decoding_cv, load_params, participants, path_epochs, path_preprocessed,
                    rest_recordings, run_participants)
from replay_common.preprocessing import bad_mask
from utils import (crop_rest, group_tpeak, predict_probas, read_events, rest_bad_segments, rest_mad, scale_samples,
                   select_null_cues, train_ovr_classifiers)

# Trains the one-vs-rest classifiers of each participant on the localizer, at its decoding time, and applies them
# to the pre and post task rest. Saves the probabilities for 03_replay.py and the nulls. Run before 02b_reordering.py,
# which reads the decoding time saved here

# parameters and output folders of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params(write=True)

# Decoding time: P['tpeak'] for everyone, or if 'group' the peak of the decoding curve averaged across participants,
# within P['tpeak_window']
tfix = P['tfix'] # time of the null samples, relative to the cue

verbose = 'error'
# read the decoding curve of a participant from its <participant>_decoding_scores.npz when that file is newer than
# the stimulus epochs of 01_preprocessing.py. The curve depends only on these epochs
reuse_decoding_scores = True
tpeaks = {}


def load_localizer_epochs(participant):
    ''' Specific and fixation epochs of the localizer saved by 01_preprocessing.py (sensors of ch_type, bad channels
    left out), the fixation epochs of the cues of P['null_cues']'''
    epochs_specific = mne.read_epochs(op.join(path_epochs, f'{participant}_epochs_specific-epo.fif'), verbose=verbose)
    epochs_fixation = mne.read_epochs(op.join(path_epochs, f'{participant}_epochs_fixation-epo.fif'), verbose=verbose)
    loc_events = read_events(None, path_preprocessed / f'{participant}_localizer-eve.fif')
    epochs_fixation = select_null_cues(epochs_fixation, P, participant, loc_events)
    return (epochs_specific.pick(picks=ch_type, exclude='bads'), epochs_fixation.pick(picks=ch_type, exclude='bads'))


def decoding_scores(participant, epochs_specific):
    ''' Sliding-decoder accuracy over time, mean across the cv folds, (n_times,), saved with its times for
    the decoding figure and group_tpeak(). Read from that file with reuse_decoding_scores when it is newer than the
    stimulus epochs.'''
    fname = path_stats / f'{participant}_decoding_scores.npz'
    epochs_fname = path_epochs / f'{participant}_epochs_specific-epo.fif'
    if reuse_decoding_scores and fname.exists() and fname.stat().st_mtime > epochs_fname.stat().st_mtime:
        with np.load(fname) as data:
            if np.allclose(data['times'], epochs_specific.times):
                print(f'{participant}: decoding curve read from {fname.name}')
                return data['scores']
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
    clf = SlidingEstimator(clf, scoring='accuracy', n_jobs=-1, verbose=verbose)
    cv = LeaveOneOut() if decoding_cv is None else StratifiedKFold(decoding_cv, shuffle=True, random_state=0)
    scores = cross_val_multiscore(clf, epochs_specific.get_data(), epochs_specific.events[:, 2] // 10,
                                  cv=cv, n_jobs=-1, verbose=verbose).mean(0)
    np.savez(fname, scores=scores, times=epochs_specific.times)
    return scores


if P['tpeak'] == 'group':
    # every participant's decoding curve is needed before the classifiers of the first one are trained
    for participant in run_participants:
        epochs_specific, _ = load_localizer_epochs(participant)
        decoding_scores(participant, epochs_specific)
    tpeak_group = group_tpeak(P, path_stats, participants, run_participants)

for participant in run_participants:

    epochs_specific, epochs_fixation = load_localizer_epochs(participant)

    if P['tpeak'] == 'group':
        # decoding curve already computed and saved by the group pass above
        tpeak = tpeak_group
        print(f'{participant}: group decoding time {tpeak*1000:.0f} ms')
    else:
        decoding_scores(participant, epochs_specific)
        tpeak = P['tpeak']
        print(f'{participant}: fixed decoding time {tpeak*1000:.0f} ms')
    tpeaks[participant] = tpeak

    # DECODING WITH BINARY CLASSIFIERS AT FIXED TIME POINT **************************************************************

    # scaled with P['scaler'] = 'scalefunc', the stimulus and the null samples each on their own
    X_specific = scale_samples(epochs_specific.get_data(tmin=tpeak, tmax=tpeak+1/100, copy=False)[:,:,0], P)
    # null samples: one per cue, before its image
    if epochs_fixation.tmin > tfix + 1e-6:
        raise RuntimeError(f"{participant}: the cue epochs start at {epochs_fixation.tmin} s, after tfix = {tfix} s: "
                           f"rerun 01_preprocessing.py")
    X_fixation = scale_samples(epochs_fixation.get_data(tmin=tfix, tmax=tfix+1/100, copy=False)[:,:,0], P)
    y_specific = epochs_specific.events[:, 2]//10
    # exactly what the classifiers are trained on, so tdlm_dummy_clf.py refits them on shuffled labels;
    # tpeak is also read by 02b_reordering.py
    np.savez(path_stats / f'{participant}_rest_train.npz', X_specific=X_specific, y_specific=y_specific,
             X_fixation=X_fixation, tpeak=tpeak, ch_names=epochs_specific.ch_names)

    classifiers = train_ovr_classifiers(X_specific, y_specific, X_fixation, P)

    # APPLY CLASSIFIERS TO POST TASK REST, AND TO PRE TASK REST AS A NEGATIVE CONTROL ********************************

    for rest_name, trigger in rest_recordings.items():
        label = f'{participant} {rest_name}'
        raw_rest = mne.io.read_raw_fif(op.join(path_preprocessed, f'{participant}_preprocessed_{rest_name}_raw.fif'), preload=True, verbose=verbose)
        events = read_events(raw_rest, path_preprocessed / f'{participant}_{rest_name}-eve.fif')
        raw_rest = crop_rest(raw_rest, events, trigger)
        # samples in bad segments (BAD_ annotations), handled in the probabilities below (P['bad_segments'])
        bad = bad_mask(raw_rest)

        X_rest = raw_rest.pick(picks=ch_type, exclude='bads').get_data()
        # MAD artifacts set to 0 (P['rest_mad']), then scaled with P['scaler'] = 'scalefunc'
        X_rest = scale_samples(rest_mad(X_rest, P, label), P)

        proba = predict_probas(classifiers, X_rest.T) # (n_times, n_states)
        # bad segments handled before the probas are saved, so that the circular-shift null has them too
        proba = rest_bad_segments(proba, bad, P, label)
        print(label, f"Probability matrix shape: {proba.shape}")

        # Save probas for each participant, with the samples in bad segments
        np.savez(path_stats / f'{participant}_probas_{rest_name}.npz', probas=proba, bad=bad)

print('\nDecoding time per participant:', {k: f'{v*1000:.0f} ms' for k, v in tpeaks.items()})
