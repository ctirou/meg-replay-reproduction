"""Bad channel and bad segment detection matching the MATLAB version of OSL (GESD), used for the Liu and
visuomotor datasets."""
import mne
import numpy as np
from scipy import stats

from .preprocessing import bad_mask


def add_bads(bads_participant, bads_rows, file, source, channels):
    ''' Adds channels to the bad channels of the participant and to the rows of its csv'''
    bads_participant.update(channels)
    bads_rows.append(dict(file=file, source=source, n_channels=len(channels), channels=';'.join(sorted(channels))))


def gesd(x, alpha=0.05, p_out=0.1, outlier_side=0, n_out=None, matlab=False):
    """Find the outliers of x with the generalized ESD test (Rosner 1983).

    Args:
        p_out: maximum fraction of outliers
        outlier_side: 0 both sides, 1 only large values, -1 only small values
        n_out: maximum number of outliers, replaces p_out when given
        matlab: False as in osl_wrappers.gesd of osl-ephys, each candidate is an outlier when its own statistic
            exceeds its critical value. True as in gesd.m of the MATLAB OSL and in Rosner 1983, all the candidates
            up to the last one exceeding its critical value are outliers, and the std is the sample std (ddof 1)

    Returns:
        Boolean array, True for the outliers
    """
    if outlier_side == 0:
        alpha = alpha / 2
    x = np.asarray(x, dtype=float)
    n = len(x)
    # the critical value needs at least 2 degrees of freedom left
    n_out = min(int(np.ceil(n * p_out)) if n_out is None else int(n_out), n - 2)
    idx = np.zeros(n, dtype=bool)
    if n_out <= 0:
        return idx
    temp = x.copy()
    R, lam = np.zeros(n_out), np.zeros(n_out)
    rm_idx = np.zeros(n_out, dtype=int)
    for j in range(n_out):
        i = j + 1
        dev = {0: np.abs(temp - np.nanmean(temp)), 1: temp - np.nanmean(temp), -1: np.nanmean(temp) - temp}[outlier_side]
        rm_idx[j] = np.nanargmax(dev)
        R[j] = dev[rm_idx[j]] / np.nanstd(temp, ddof=1 if matlab else 0)
        temp[rm_idx[j]] = np.nan
        t = stats.t.ppf(1 - alpha / (n - i + 1), n - i - 1)
        lam[j] = (n - i) * t / np.sqrt((n - i - 1 + t ** 2) * (n - i + 1))
    if matlab:
        significant = np.flatnonzero(R > lam)
        if len(significant):
            idx[rm_idx[:significant[-1] + 1]] = True
    else:
        idx[rm_idx[R > lam]] = True
    return idx


def annotate_bad_segments(raw, segment_len, alpha=0.05, mode=None, description='BAD_segment'):
    """Annotates the windows of segment_len samples whose std (across the magnetometers) is an outlier.
    mode='diff': on the first derivative, to catch jumps. Already annotated segments are left out, as in OSL.
    Returns the segments found, [(onset, duration)] in s from the start of the file"""
    picks = mne.pick_types(raw.info, meg='mag', ref_meg=False, exclude='bads')
    X, times = raw.get_data(picks=picks, reject_by_annotation='omit', return_times=True)
    if mode == 'diff':
        # derivative set to 0 across the segments already left out, where the joined data jumps (not done in OSL)
        gaps = np.diff(times) > 1.5 / raw.info['sfreq']
        X, times = np.diff(X, axis=1), times[1:]
        X[:, gaps] = 0
    starts = np.arange(0, X.shape[1], segment_len)
    # the last window takes the remaining samples, as in OSL
    bounds = list(zip(starts, list(starts[1:]) + [X.shape[1]]))
    bad_windows = gesd([X[:, a:b].std() for a, b in bounds], alpha)
    mask = np.zeros(X.shape[1], dtype=bool)
    for (a, b), bad in zip(bounds, bad_windows):
        mask[a:b] = bad
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    on, off = edges[::2], edges[1::2] - 1
    onsets, durations = times[on], times[off] - times[on] + 1 / raw.info['sfreq']
    if len(on):
        # raw.annotations onsets are counted from the measurement date when there is one
        offset = raw.first_time if raw.annotations.orig_time is not None else 0
        raw.annotations.append(onset=onsets + offset, duration=durations,
                               description=f'{description}{"_diff" if mode == "diff" else ""}')
    # the GESD test finds at most 10% of the windows: if it reaches that, the proportion rejected is set by the cap
    capped = bad_windows.sum() >= np.ceil(0.1 * len(bad_windows))
    if capped:
        print(f"    WARNING: {bad_windows.sum()}/{len(bad_windows)} windows bad{' on the derivative' if mode == 'diff' else ''}, "
              f"the maximum of the GESD test")
    return [(round(float(o), 2), round(float(d), 2)) for o, d in zip(onsets, durations)]


def find_bad_channels(raw, alpha=0.05):
    """Magnetometers whose std, outside the bad segments, is an outlier"""
    picks = mne.pick_types(raw.info, meg='mag', ref_meg=False, exclude='bads')
    X = raw.get_data(picks=picks, reject_by_annotation='omit')
    return [raw.ch_names[p] for p in picks[gesd(X.std(axis=1), alpha)]]


def detect_bads_matlab(raw, segment_len=100, alpha=0.05, max_iter=5, max_bad_channels=10, p_out_segments=0.2,
                       label=''):
    """Detect bad channels and bad segments of raw (in place) as osl_detect_artefacts.m of the MATLAB OSL.

    The magnetometers are cut into windows of segment_len samples (1 s windows by default in MATLAB). Each
    iteration runs a GESD test on the std of each good channel over the good windows, then on the std of each good
    window over the good channels, until an iteration finds nothing new or max_iter is reached. New bad windows are
    annotated BAD_segment and new bad channels are added to raw.info['bads'].

    Differences with detect_bads, which follows osl-ephys:
    - GESD with the MATLAB rule (gesd with matlab=True): all candidates up to the last significant one are
      outliers, which finds more outliers when an early candidate falls just below its critical value
    - iterated up to max_iter times instead of a single pass, the bad channels before the bad segments
    - up to p_out_segments of the remaining windows per iteration, instead of the p_out default of gesd once
    - at most max_bad_channels new bad channels
    - no detection on the first derivative
    - detection on raw itself, with no band filtering
    - fixed windows with the samples after the last full window left out, instead of a last window holding the
      remaining samples
    - the windows overlapping an existing BAD_ annotation are excluded from the tests, instead of the annotated
      samples being omitted and the data joined across them

    Args:
        p_out_segments: maximum fraction of the remaining windows found bad at each iteration
        label: name of the file in the printed summary

    Returns:
        The new bad channels
    """
    picks = mne.pick_types(raw.info, meg='mag', ref_meg=False, exclude='bads')
    n_windows = raw.n_times // segment_len
    n_kept = n_windows * segment_len
    X_windows = raw.get_data(picks=picks)[:, :n_kept].reshape(len(picks), n_windows, segment_len)
    already_bad = bad_mask(raw)[:n_kept].reshape(n_windows, segment_len).any(axis=1)
    bad_windows = already_bad.copy()
    good_channels = np.ones(len(picks), dtype=bool)

    for _ in range(max_iter):
        found = False
        n_new_channels = (~good_channels).sum()
        if good_channels.sum() > 1 and n_new_channels < max_bad_channels:
            X_good = X_windows[good_channels][:, ~bad_windows]
            channel_std = X_good.reshape(len(X_good), -1).std(axis=1, ddof=1)
            new_bad = gesd(channel_std, alpha, n_out=max_bad_channels - n_new_channels, matlab=True)
            if new_bad.any():
                good_channels[np.flatnonzero(good_channels)[new_bad]] = False
                found = True
        good_window_idx = np.flatnonzero(~bad_windows)
        if len(good_window_idx) < 3:
            break
        X_good = X_windows[good_channels][:, good_window_idx].transpose(1, 0, 2)
        window_std = X_good.reshape(len(good_window_idx), -1).std(axis=1, ddof=1)
        new_bad = gesd(window_std, alpha, p_out=p_out_segments, matlab=True)
        if new_bad.any():
            bad_windows[good_window_idx[new_bad]] = True
            found = True
        if not found:
            break

    new_windows = bad_windows & ~already_bad
    edges = np.flatnonzero(np.diff(np.r_[0, new_windows.astype(int), 0]))
    on, off = edges[::2], edges[1::2]
    onsets = raw.times[on * segment_len]
    durations = (off - on) * segment_len / raw.info['sfreq']
    if len(on):
        # raw.annotations onsets are counted from the measurement date when there is one
        offset = raw.first_time if raw.annotations.orig_time is not None else 0
        raw.annotations.append(onset=onsets + offset, duration=durations, description='BAD_segment')
    bad_chs = [raw.ch_names[p] for p in picks[~good_channels]]
    raw.info['bads'] = sorted(set(raw.info['bads']) | set(bad_chs))
    if len(bad_chs) == max_bad_channels:
        print(f"    WARNING: {label}: max_bad_channels reached, there may be more bad channels")
    segments = [(round(float(o), 2), round(float(d), 2)) for o, d in zip(onsets, durations)]
    rejected = 1 - raw.get_data(picks=[0], reject_by_annotation='omit').shape[1] / raw.n_times
    print(f"{label}: {len(segments)} bad segment(s) {segments}, {100 * rejected:.1f}% of the recording rejected, "
          f"bad channels: {bad_chs}")
    return bad_chs
