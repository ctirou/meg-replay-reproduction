"""Group sequenceness of pre-task and post-task rest, with its nulls.

Reads, for every participant in config.participants, from the stats folder of the analysis:
    {subject}_sequenceness_pre_rest.pkl, {subject}_sequenceness_post_rest.pkl   03_replay.py
        dict(fwd=, bkw=), each (n_shuf, max_lag + 1), row 0 the real transition matrix
    {subject}_dummy-rest-{pre|post}.pkl                                        04a_null_dummy_clf.py
    {subject}_shift-rest-{pre|post}.pkl                                        04b_null_circular_shift.py
        dict(fwd=, bkw=), each (n_null, max_lag + 1), real transition matrix only, not de-biased

Missing nulls are left out of the figure. Run from anywhere: python plots/replay_plot_fig2.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import load_params, participants
from replay_common.plotting import NULL_STYLES, null_handles, plot_null_lines
from replay_common.stats import ALPHA, cluster_signflip, load_null, signflip_maxt, summarise

P, data_dir, out_dir = load_params()
subjects = participants

# real sequenceness file of each period, as named by 03_replay.py
seq_fnames = {'pre': '{subject}_sequenceness_pre_rest.pkl',
              'post': '{subject}_sequenceness_post_rest.pkl'}

pre_color = "#81A684"
post_color = "#57886C"
periods = [('pre', pre_color), ('post', post_color)]

n_perms = 10000
sfreq = 100  # Hz, one lag = 10 ms
# fixed y limits, taken from the original figures: check that the curves and thresholds fit
ylim_overlay = (-0.02, 0.02)
ylim_panels = (-0.04, 0.04)

# sf[period], sb[period]: (n_subjects, n_perms, n_lags)
sf, sb = dict(), dict()
for period, _ in periods:
    seqs = [pickle.load(open(data_dir / seq_fnames[period].format(subject=subject), "rb")) for subject in subjects]
    sf[period] = np.array([seq['fwd'] for seq in seqs])
    sb[period] = np.array([seq['bkw'] for seq in seqs])

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# pre-task and post-task rest on one axis
# curves and thresholds are coloured by period, the line style of a threshold gives its null
fig, ax = plt.subplots(1, 1, figsize=(7, 3), layout='tight')
all_clusters = dict()
null_drawn = set()  # nulls found for at least one period, for the legend
results = dict()  # per period, reused by the figures with one panel per period below
for period, color in periods:
    seq_f, seq_b = sf[period], sb[period]  # (n_subjects, n_perms, n_lags)
    sx = seq_f[:, 0] - seq_b[:, 0]  # row 0 is the real transition matrix
    times = np.arange(sx.shape[-1]) / sfreq
    maxt = signflip_maxt(sx, n_perms=n_perms)
    clusters, _, t_thresh = cluster_signflip(sx, n_perms=n_perms)
    stats_out = dict(maxt=maxt, clusters=clusters, t_thresh=t_thresh)
    all_clusters[period] = (clusters, color)
    # 95th percentile of the state permutations (rows 1:): max |group mean| over lags per permutation (lag 0 excluded)
    diff = seq_f - seq_b  # (n_subjects, n_perms, n_lags)
    perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:, 1:], axis=0)), axis=-1)
    thresh_95 = np.quantile(perm_maxes, 0.95)
    ax.axhline(thresh_95, color=color, linestyle=NULL_STYLES['perm']['linestyle'], linewidth=1)
    ax.axhline(-thresh_95, color=color, linestyle=NULL_STYLES['perm']['linestyle'], linewidth=1)
    # 95th percentile of the dummy classifiers and circular shifts, same statistic
    nulls = {kind: load_null([data_dir / f"{subject}_{kind}-rest-{period}.pkl" for subject in subjects])
             for kind in ['dummy', 'shift']}
    null_threshs = plot_null_lines(ax, nulls, lw=1, color=color)
    null_drawn.update(null_threshs)
    results[period] = dict(maxt=maxt, clusters=clusters, thresh_95=thresh_95, nulls=nulls)
    ax.plot(times, maxt['mean'], color=color, lw=1.8)
    ax.fill_between(times, maxt['mean'] - maxt['se'], maxt['mean'] + maxt['se'],
                    color=color, alpha=.25, lw=0)
    print(summarise({'fwd-bkw': stats_out}, f"{period}-rest", sfreq=sfreq))
    print(f"  95th: perm {thresh_95:.4f}" + "".join(f", {kind} {t:.4f} (n = {nulls[kind][0].shape[0]} subjects)"
                                                 for kind, t in null_threshs.items()))

ax.axhline(0, color='0.6', lw=.8)
ax.set_ylabel('Sequenceness', fontstyle='italic')
ax.set_xlabel('Time lag (s)', fontstyle='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
if ylim_overlay is not None:
    ax.set_ylim(*ylim_overlay)

# significant clusters as one bar per period under the curves
lo, hi = ax.get_ylim()
step = (hi - lo) * 0.035
for k, (period, (clusters, color)) in enumerate(all_clusters.items()):
    for cl in clusters:
        if cl['pvalue'] < ALPHA:
            ax.plot([times[cl['first']], times[cl['last']]], [lo - step * (k + 1)] * 2,
                    color=color, lw=4, solid_capstyle='butt')
ax.set_ylim(lo - step * (len(all_clusters) + 0.5), hi)

# periods by colour, nulls by line style, cluster bars in the colour of their period
handles = [plt.Line2D([], [], color=color, lw=1.8, label=period.capitalize()) for period, color in periods]
handles += null_handles(['perm'] + [kind for kind in ['dummy', 'shift'] if kind in null_drawn], lw=1, color='0.3')
handles.append(plt.Line2D([], [], color='0.3', lw=4, label='cluster p < .05'))
ax.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
fig.savefig(out_dir / f'pre-post.png', dpi=150, bbox_inches='tight')


def plot_panels(axes, grid=True):
    ''' One period per axis: curve, its 95th percentile thresholds and its significant clusters, with a grid if grid.'''
    for ax, (period, color) in zip(axes, periods):
        res = results[period]
        ax.axhline(res['thresh_95'], linewidth=1, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
        ax.axhline(-res['thresh_95'], linewidth=1, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
        plot_null_lines(ax, res['nulls'], lw=1)
        ax.axhline(0, color='0.6', lw=.8)
        ax.plot(times, res['maxt']['mean'], color=color, lw=1.8)
        ax.fill_between(times, res['maxt']['mean'] - res['maxt']['se'], res['maxt']['mean'] + res['maxt']['se'],
                        color=color, alpha=.25, lw=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if grid:
            ax.grid(True, which='major', alpha=0.4, zorder=0)
            ax.minorticks_on()
            ax.grid(True, which='minor', alpha=0.1, linestyle=':', zorder=0)
    if ylim_panels is not None:
        axes[0].set_ylim(*ylim_panels)
    # significant clusters as a bar inside the bottom of each axis (after plotting, as y axis is shared)
    lo, hi = axes[0].get_ylim()
    step = (hi - lo) * 0.045
    for ax, (period, color) in zip(axes, periods):
        for cl in results[period]['clusters']:
            if cl['pvalue'] < ALPHA:
                ax.plot([times[cl['first']], times[cl['last']]], [lo + step, lo + step],
                        color=color, lw=4, solid_capstyle='butt')
    axes[0].set_yticklabels([])


# same, one panel per period, side by side, without grid
fig, axes = plt.subplots(1, len(periods), figsize=(8 * len(periods) / 3, 3), sharex=True, sharey=True, layout='constrained')
plot_panels(axes, grid=False)
for ax in axes:
    ax.set_xlabel('Time lag (s)', fontstyle='italic')
fig.savefig(out_dir / f'pre-post-panels.pdf', dpi=150, bbox_inches='tight', transparent=True)

# same, one panel per period, stacked vertically
fig, axes = plt.subplots(len(periods), 1, figsize=(3.5, 6 * len(periods) / 3), sharex=True, sharey=True, layout='constrained')
plot_panels(axes)
axes[-1].set_xlabel('Time lag (s)', fontstyle='italic')
fig.savefig(out_dir / f'pre-post-panels-vertical.pdf', dpi=150, bbox_inches='tight', transparent=True)
