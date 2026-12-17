"""Functions specific to the Liu et al. (2019) dataset. The functions shared with the other datasets are in
replay_common."""
import mne
import numpy as np

from replay_common import preprocessing
from replay_common.preprocessing import artifact_to_zero


# ===== events =====

def read_events(raw, fname, verbose='error'):
    """Events saved by 01_preprocessing.py (found at the original sampling rate, before resampling). Falls back to
    mne.find_events on raw (at 100 Hz) for files preprocessed before the events were saved"""
    if fname.exists():
        return mne.read_events(fname, verbose=verbose)
    print(f"    WARNING: {fname.name} not found, events found again on the 100 Hz data: rerun 01_preprocessing.py")
    return mne.find_events(raw, stim_channel='UPPT001', min_duration=0.002, verbose=verbose)


# ===== artifacts of the rest data and of the reordered localizer =====

def rest_mad(X, P, label):
    """artifact_to_zero on the rest data X (n_channels, n_timepoints) with the threshold and window of P, when
    P['rest_mad'] is not None (otherwise X unchanged). Prints the share of the values zeroed."""
    if P['rest_mad'] is None:
        return X
    X, n_rejects = artifact_to_zero(X, MAD_threshold=P['rest_mad'], window_to_zero=P['rest_mad_window'])
    print(f"{label}: {100 * n_rejects / X.size:.2f}% of the values zeroed (MAD > {P['rest_mad']:g})")
    return X


def cue_upright(events, cue_codes):
    """Check, for every cue of events, whether the next image after it is the upright one of its stimulus (cue code
    + 1, upside down + 2).

    Returns:
        Boolean array, one value per event of events whose code is in cue_codes, in their order
    """
    cue_events = mne.pick_events(events, include=list(cue_codes))
    image_events = mne.pick_events(events, include=[c + d for c in cue_codes for d in (1, 2)])
    next_image = np.searchsorted(image_events[:, 0], cue_events[:, 0])
    return np.array([i < len(image_events) and image_events[i, 2] == code + 1
                     for i, code in zip(next_image, cue_events[:, 2])], dtype=bool)


def select_null_cues(epochs_fixation, P, label='', events=None):
    """Get the fixation epochs of the cues of P['null_cues']: all of them, or those of trials with an upright image.

    The upright column of the metadata written by 01_preprocessing.py is used when present. Otherwise it is computed
    from events, the localizer events the epochs were made from: epochs_fixation.selection indexes their cues.
    """
    if P['null_cues'] == 'all':
        return epochs_fixation
    if epochs_fixation.metadata is not None and 'upright' in epochs_fixation.metadata:
        return epochs_fixation[epochs_fixation.metadata['upright'].to_numpy(dtype=bool)]
    if events is None:
        raise RuntimeError(f"{label}: the fixation epochs have no upright column, rerun 01_preprocessing.py")
    cue_codes = sorted(epochs_fixation.event_id.values())
    upright = cue_upright(events, cue_codes)
    if len(upright) != len(epochs_fixation.drop_log) or not np.array_equal(
            mne.pick_events(events, include=cue_codes)[epochs_fixation.selection, 2], epochs_fixation.events[:, 2]):
        raise RuntimeError(f"{label}: the cues of the localizer events do not match the fixation epochs")
    return epochs_fixation[upright[epochs_fixation.selection]]


def scale_samples(X, P):
    """replay_common.preprocessing.scale_samples with the percentile of the Liu pipeline: the 'midpoint' method, as the
    MATLAB prctile of scaleFunc.m (Lyu et al. 2025)."""
    return preprocessing.scale_samples(X, P, method='midpoint')


def rest_bad_segments(proba, bad, P, label=None):
    """P['bad_segments'] applied to the (n_times, n_states) rest probabilities, bad the (n_times,) mask of bad_mask:
    None: unchanged; 'nan': the bad samples set to NaN, left out of the first-stage regression of compute_1step"""
    if P['bad_segments'] is None:
        return proba
    if label is not None:
        print(f"{label}: {100 * bad.mean():.1f}% of the samples in bad segments ({P['bad_segments']})")
    proba = proba.copy()
    proba[bad] = np.nan
    return proba


def crop_rest(raw, events, trigger, duration=5 * 60):
    """duration s of raw from the first event with code trigger (rest_recordings of config.py)"""
    sample = events[events[:, 2] == trigger][0, 0]
    # event samples count from the start of the acquisition, crop times from the first sample of the raw
    tmin = sample / raw.info['sfreq'] - raw.first_time
    return raw.copy().crop(tmin=tmin, tmax=tmin + duration)


# ===== reordered localizer =====

def reordered_folds(labels):
    """Get the (train_index, test_index) folds of the reordered localizer, stratified by the trial labels."""
    from sklearn.model_selection import StratifiedKFold
    n_splits = max(2, len(labels) // 40) if len(labels) >= 40 else 2
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(np.zeros(len(labels)), labels))


def reorder_windows(windows, labels, sequence, seq_offset):
    """Put the held-out trials of a fold in the order of sequence, continued from position seq_offset.

    For each state of the sequence, the first trial left with that label is taken. The sequence stops at its first
    state with no trial left.

    Args:
        windows: (n_channels, n_samples) data of each held-out trial
        labels: state of each held-out trial

    Returns:
        The reordered data (n_channels, n_times) and the number of trials in it
    """
    labels, windows = list(labels), list(windows)
    ordered = []
    for label in np.take(sequence, np.arange(seq_offset, seq_offset + len(labels)), mode='wrap'):
        if label not in labels:
            break
        i = labels.index(label)
        ordered.append(windows[i])
        del labels[i], windows[i]
    return np.concatenate(ordered, axis=1), len(ordered)


# ===== classifiers and TDLM =====

def ovr_classifier(n_samples, P):
    """Unfitted one-vs-rest classifier of one state, trained on n_samples (target, fixation and other states),
    with the scaler, L1 penalty, class weights and solver of P. The same in the real analyses and the nulls.
    With P['scaler'] = 'scalefunc' the classifier has no scaler: the data are scaled beforehand (scale_samples)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # l1_ratio=1 is pure L1: it replaces penalty='l1', deprecated in sklearn 1.8
    clf = LogisticRegression(l1_ratio=1, C=1 / (P['l1_lambda'] * n_samples), class_weight=P['class_weight'],
                             solver=P['solver'], max_iter=10000, random_state=42)  # saga visits the samples in random order
    if P['scaler'] == 'scalefunc':
        return make_pipeline(clf)
    return make_pipeline(StandardScaler(), clf)


def train_ovr_classifiers(X_specific, y_specific, X_fixation, P):
    """One binary classifier per state: the state (1) against the fixation samples and the other states (0).
    Returns {state: fitted classifier}, states sorted"""
    classifiers = {}
    for label in [int(i) for i in np.unique(y_specific)]:
        X = np.vstack([X_specific[y_specific == label], X_fixation, X_specific[y_specific != label]])
        y = np.concatenate([np.ones((y_specific == label).sum()),
                            np.zeros(X_fixation.shape[0] + (y_specific != label).sum())])
        clf = ovr_classifier(len(y), P)
        clf.fit(X, y)
        classifiers[label] = clf
    return classifiers


def predict_probas(classifiers, X):
    """(n_times, n_states) probabilities of the classifiers on X (n_times, n_channels), one column per state"""
    return np.stack([clf.predict_proba(X)[:, 1] for clf in classifiers.values()], axis=1)


def transition_matrix(seq1='ACGD', seq2='HEBF', n_states=8):
    """Get the transitions of the two learned sequences, each a string of states (A = state 1)."""
    import tdlm
    return tdlm.utils.seq2tf(sequence=seq1, n_states=n_states) + tdlm.utils.seq2tf(sequence=seq2, n_states=n_states)


def group_tpeak(P, path_stats, participants, run_participants):
    """Decoding time for tpeak='group': the peak, within P['tpeak_window'], of the decoding accuracy averaged across
    participants, from the <participant>_decoding_scores.npz saved by 02_classifier_training.py"""
    scores = []
    for participant in participants:
        with np.load(path_stats / f'{participant}_decoding_scores.npz') as data:
            scores.append(data['scores'])
            times = data['times']
    mean = np.mean(scores, axis=0)
    in_window = (times >= P['tpeak_window'][0]) & (times <= P['tpeak_window'][1])
    tpeak = float(times[in_window][mean[in_window].argmax()])
    print(f'group decoding peak {mean[in_window].max():.3f} at {tpeak*1000:.0f} ms')
    # when only some participants rerun, the others keep the classifiers trained at the group peak of their last run:
    # a new peak would mix two decoding times in one folder
    for participant in [s for s in participants if s not in run_participants]:
        fname = path_stats / f'{participant}_rest_train.npz'
        if fname.exists():
            with np.load(fname) as data:
                saved = float(data['tpeak'])
            if not np.isclose(saved, tpeak):
                raise RuntimeError(f"The group decoding peak is now {tpeak*1000:.0f} ms, but {participant} was trained "
                                   f"at {saved*1000:.0f} ms: rerun all participants (unset TDLM_SUBJS)")
    return tpeak
