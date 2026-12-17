"""Group-level statistics for the replay rates of the Buch et al. 2021 method, across replay durations.

The method gives one replay rate per subject, rest period, target sequence and duration, not a sequenceness curve over
lags, and there are no state shuffles to de-bias with. The tests are therefore run on paired contrasts, which are
centred on zero under the null (inter - pre, post - pre, forward - control, ...):

  sign-flip       random-effects test across subjects, flipping the sign of a random subset of the contrast curves,
                  with max-t across durations (family-wise) and cluster mass over adjacent durations.

The dummy-decoder (buch_stats_dummy.py) and circular-shift (buch_stats_circular.py) nulls test the rates themselves. As
the rate scale changes by two orders of magnitude between 25 ms and 2.5 s, a single threshold across durations (the
max over lags of data_coum) would only reflect the shortest durations: their 95th percentile is taken duration by
duration (pointwise), on the group mean of the k-th null draw of every subject.
"""
import pickle
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

# the sign-flip tests, shared with the other datasets
from replay_common.stats import ALPHA, N_PERMS, cluster_signflip, signflip_maxt

def contrast_stats(sx, n_perms=N_PERMS):
    """Both sign-flip tests of (n_subjects, n_durations) paired contrasts."""
    maxt = signflip_maxt(sx, n_perms=n_perms)
    clusters, _, t_thresh = cluster_signflip(sx, n_perms=n_perms)
    return dict(maxt=maxt, clusters=clusters, t_thresh=t_thresh)


# line style of each null threshold, shared by the plotting scripts
NULL_STYLES = {'dummy': dict(color='#E1AF00', linestyle='--', label='Dummy decoders'),
               'shift': dict(color='#3B9AB2', linestyle=':', label='Circular shift')}


def load_rates(fnames, key='rates'):
    """Stacks the real rates saved by buch_replay.py / buch_play.py, missing files skipped.
    Returns (rates (n_found, ...), indices of the files found)."""
    rates, found = [], []
    for i, fname in enumerate(fnames):
        if not fname.exists():
            continue
        rates.append(np.load(fname, allow_pickle=True)[key])
        found.append(i)
    return np.array(rates), found


def load_null(fnames):
    """Stacks the null rates saved by buch_stats_dummy.py / buch_stats_circular.py.

    fnames : one pickle per subject, holding {'rates': (n_null, n_labels, n_targets, n_durations), ...}. Missing files
             are skipped.
    Returns (n_found, n_null, n_labels, n_targets, n_durations), or None if no file was found.
    """
    rates = []
    for fname in fnames:
        if not fname.exists():
            continue
        with open(fname, 'rb') as f:
            rates.append(np.asarray(pickle.load(f)['rates'], dtype=float))
    if not rates:
        return None
    n_null = min(len(x) for x in rates)  # same number of null draws for everyone
    return np.array([x[:n_null] for x in rates])


def null_curve(null, q=0.95):
    """q-quantile, duration by duration, of the group mean of the k-th null draw (draws are independent across subjects).
    null : (n_subjects, n_null, ..., n_durations). Returns (..., n_durations)."""
    return np.quantile(np.nanmean(null, axis=0), q, axis=0)


def null_pvalues(observed, null):
    """Pointwise p value of the observed group mean (n_durations,) against the group means of the null draws,
    null (n_subjects, n_null, n_durations)."""
    group = np.nanmean(null, axis=0)
    return (np.count_nonzero(group >= observed, axis=0) + 1) / (group.shape[0] + 1)


def plot_null_curves(ax, x, nulls, lw=1.5, color=None):
    """Draws the pointwise 95th percentile of each available null, nulls = {'dummy': (n_subjects, n_null, n_durations)
    or None, ...}. color overrides the colour of NULL_STYLES, keeping its line style. Returns the curves, for printing."""
    curves = dict()
    for name, null in nulls.items():
        if null is None:
            continue
        curves[name] = null_curve(null)
        style = {k: v for k, v in NULL_STYLES[name].items() if k != 'label'}
        if color is not None:
            style['color'] = color
        ax.plot(x, curves[name], linewidth=lw, **style)
    return curves


def null_handles(names=('dummy', 'shift'), lw=1.5, color=None):
    """Legend handles of the null thresholds, color overriding the colour of NULL_STYLES."""
    return [plt.Line2D([], [], linewidth=lw, **{**NULL_STYLES[name], **({'color': color} if color else {})})
            for name in names]


def rate_curve(ax, arr, color, marker=None, label=None, lw=1.8, x=None):
    """Group mean of (n_subjects, n_durations) rates, smoothed, with a 95% band (+/- 1.96 SEM), in the style of the
    paper's Figure 2B. x gives the position of each duration (evenly spaced if None); a marker also draws the dots."""
    x = np.arange(arr.shape[1]) if x is None else np.asarray(x, float)
    xf = np.linspace(x[0], x[-1], 400)
    m = np.nanmean(arr, 0)
    se = np.nanstd(arr, 0, ddof=1) / np.sqrt(np.isfinite(arr).sum(0))
    ax.fill_between(xf, PchipInterpolator(x, m - 1.96 * se)(xf), PchipInterpolator(x, m + 1.96 * se)(xf),
                    color=color, alpha=.25, lw=0)
    ax.plot(xf, PchipInterpolator(x, m)(xf), color=color, lw=lw, label=None if marker else label)
    if marker:
        ax.plot(x, m, marker, color=color, mec='w', mew=.5, ms=4, linestyle='none', label=label)


def duration_axis(ax, durations, step=1, label='Replay duration (ms)'):
    """Evenly spaced replay durations (ms), one tick label every step durations."""
    x = np.arange(len(durations))
    ax.set_xticks(x[::step], [f'{d:g}' for d in np.asarray(durations)[::step]], rotation=-90)
    ax.set_xlim(-.3, len(durations) - .7)
    ax.set_xlabel(label, fontstyle='italic')


def lag_axis(ax, durations, ticks=(0.01, 0.025, 0.05, 0.1, 0.2, 0.5), seq_len=5):
    """Evenly spaced lags between successive keys (s), a replay of the seq_len keys lasting seq_len lags, horizontal
    labels at a few of them only, as they are not evenly spaced in time."""
    lags = np.asarray(durations) / seq_len / 1000
    duration_axis(ax, lags, label='Lag (s)')
    ax.set_xticks([int(np.flatnonzero(np.isclose(lags, t))[0]) for t in ticks], [f'{t:g}' for t in ticks], rotation=0)
    ax.set_xticks(np.arange(len(lags)), minor=True)


def cluster_bars(ax, clusters, y, color, lw=4, x=None, pad=.4):
    """Significant clusters as a bar at height y, covering their durations +/- pad, x giving the position of each
    duration (evenly spaced if None)."""
    for cl in clusters:
        if cl['pvalue'] < ALPHA:
            first, last = (cl['first'], cl['last']) if x is None else (x[cl['first']], x[cl['last']])
            ax.plot([first - pad, last + pad], [y, y], color=color, lw=lw, solid_capstyle='butt')


def lag_ms_axis(ax, label='Lag (s)', scale=1000):
    """Linear lag axis, positions in ms and tick labels divided by scale: in s by default, as in the data_coum
    figures, in ms with scale=1."""
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v / scale:g}'))
    ax.set_xlabel(label, fontstyle='italic')


def summarise(stats_out, name, durations):
    """One text line per contrast, for the run log and the results table."""
    lines = []
    for contrast, s in stats_out.items():
        sig = [c for c in s['clusters'] if c['pvalue'] < ALPHA]
        best = min((c['pvalue'] for c in s['clusters']), default=np.nan)
        spans = ', '.join(f"{durations[c['first']]:.0f}-{durations[c['last']]:.0f} ms "
                          f"(p={c['pvalue']:.4f})" for c in sig) or 'none'
        lines.append(f'  {name:12s} {contrast:16s} max-t p = {s["maxt"]["pvalue"]:.4f}   '
                     f'best cluster p = {best:.4f}   significant clusters: {spans}')
    return '\n'.join(lines)


def signflip_thresholds(s, units='replays/s'):
    """One text line with the thresholds of both sign-flip tests of stats_out entry s (contrast_stats output):
    max-t critical |t| (and observed max |t|), cluster-forming |t|, and the max-t threshold in data units
    (t_crit times the standard error, which varies over lags, hence its range)."""
    m = s['maxt']
    thr = m['threshold'][np.isfinite(m['threshold'])]
    rng = f"{thr.min():.4f}-{thr.max():.4f}" if thr.size else 'nan'
    return (f"  sign-flip: max-t t_crit {m['t_crit']:.3f} (t_obs {m['t_obs']:.3f}), "
            f"cluster-forming |t| > {s['t_thresh']:.3f}, max-t threshold in {units} {rng} over lags")
