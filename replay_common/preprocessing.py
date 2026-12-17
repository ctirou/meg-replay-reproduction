"""Cleaning, scaling and re-ordering of MEG data shared by the TDLM analyses (Liu and visuomotor datasets)."""
import mne
import numpy as np
from scipy.ndimage import convolve1d


# Change by putting them as NaN in the GLM
def artifact_to_zero(X, MAD_threshold=7, window_to_zero=10):
    """Sets to 0 the values of X (n_channels, n_timepoints) above MAD_threshold MADs of their channel, with
    window_to_zero samples around them (convn of the MATLAB code). Returns the cleaned X and the number of values zeroed"""
    X_mad = np.median(np.abs(X - np.median(X, axis=1, keepdims=True)), axis=1)
    # mask: 1 = good sample, NaN = outlier, expanded around each outlier, per channel
    nmsk = np.ones_like(X, dtype=float)
    nmsk[np.abs(X) > (MAD_threshold * X_mad[:, np.newaxis])] = np.nan
    nmsk = convolve1d(nmsk, np.ones(window_to_zero), axis=1, mode='constant', cval=1.0) / float(window_to_zero)
    X_cleaned = X * nmsk
    n_rejects = np.isnan(X_cleaned).sum()
    X_cleaned[np.isnan(X_cleaned)] = 0
    return X_cleaned, n_rejects


def artifact_to_zero_epochs(X_3d, MAD_threshold=7, window_to_zero=10):
    """
    Wrapper to apply artifact_to_zero on 3D data (Epochs x Channels x Time).

    Args:
        X_3d : ndarray (n_epochs, n_channels, n_times)

    Returns:
        X_cleaned_3d : ndarray (same shape as input)
        total_rejects : int (sum of all rejected samples across all epochs)
    """
    # Use list comprehension to apply the 2D function to each epoch
    # We unpack the result tuple (cleaned_data, n_rej) immediately
    results = [artifact_to_zero(epoch, MAD_threshold, window_to_zero) for epoch in X_3d]

    # 'results' is a list of tuples: [(clean_epoch_1, rej_1), (clean_epoch_2, rej_2), ...]
    # We separate them back into arrays and sums
    X_cleaned_3d = np.array([res[0] for res in results])
    total_rejects = sum(res[1] for res in results)

    return X_cleaned_3d, total_rejects


def bad_mask(raw):
    """Boolean (n_times,) of the samples of raw within a BAD_ annotation"""
    return np.isnan(raw.get_data(picks=[0], reject_by_annotation='NaN', verbose='error')[0])


def overlaps_bad(raw, events, tmin, tmax):
    """Boolean (n_events,): the epochs from tmin to tmax (s) around the events that overlap a BAD_ annotation of raw,
    as the ones mne.Epochs drops"""
    bad = bad_mask(raw)
    start, stop = int(round(tmin * raw.info['sfreq'])), int(round(tmax * raw.info['sfreq']))
    onsets = events[:, 0] - raw.first_samp
    return np.array([bad[max(onset + start, 0):onset + stop + 1].any() for onset in onsets], dtype=bool)


def scale_samples(X, P, method):
    """Get X divided by the 95th percentile of its absolute values, all channels together, for P['scaler'] =
    'scalefunc' (scaleFunc.m of Lyu et al. 2025, applied to each data set on its own); otherwise, or when X has no
    sample (no null samples kept), X unchanged.

    method: percentile method of np.percentile. The Liu pipeline uses 'midpoint' (as the MATLAB prctile), the
    visuomotor pipeline numpy's default, 'linear'."""
    if P['scaler'] != 'scalefunc' or X.size == 0:
        return X
    return X / np.percentile(np.abs(X), 95, method=method)


def reorder(random_events, events, raw_rd, dur=200, nsamples=33, verbose='error'):
    """
    Reorder random events to match the given sequence.

    Parameters:
    random_events -- array of random events
    events -- target sequence of events
    raw_rd -- raw data corresponding to random events
    dur -- duration (in samples) of pre-task and post-task data
    nsamples -- window duration in samples
    verbose -- verbosity of mne.io.RawArray

    Returns:
    Reordered raw data, original random event indices, and reordered events.
    """
    events = list(events)
    orig_nums = []
    events_reord = []
    raw_Xrd = raw_rd.get_data()
    raw_reord = []
    new_sample = 0
    first_samp = raw_rd.first_samp

    # Start reordered random with the first seconds of random raw
    # (dur=0 means no padding at all: raw_Xrd[:, -0:] would be the whole array)
    if dur:
        raw_reord.append(raw_Xrd[:, :dur])
        new_sample += dur

    random_events_numbers = np.arange(len(random_events))
    for event in events:
        if event[2] in random_events[:, 2]:
            index = random_events[:, 2].tolist().index(event[2])
            orig_nums.append(random_events_numbers[index])
            samp = random_events[index, 0] - first_samp
            raw_reord.append(raw_Xrd[:, samp : samp + nsamples])
            random_events = np.delete(random_events, index, axis=0)
            random_events_numbers = np.delete(random_events_numbers, index, axis=0)
            events_reord.append([new_sample, 0, event[2]])
            new_sample += nsamples
        else:
            break
    # End reordered random with the last seconds of random raw
    if dur:
        raw_reord.append(raw_Xrd[:, -dur:])
    orig_nums_reord = np.array(orig_nums)
    events_reord = np.array(events_reord)
    raw_reord = np.concatenate(raw_reord, axis=1)
    raw_reord = mne.io.RawArray(raw_reord, raw_rd.info, verbose=verbose)

    return raw_reord, orig_nums_reord, events_reord
