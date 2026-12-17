"""Fig. 2c (Buch): forward detection rates of the pre-task, inter-practice and post-task rest (buch_replay.py),
with the sign-flip clusters of the inter - pre and post - pre contrasts (pre-inter-post-panels-{suffix}{x_tag}.pdf;
inter-post{suffix}{x_tag}.pdf overlays the two contrasts with the null curves of buch_stats_dummy.py and
buch_stats_circular.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

from buch_base import SEQ_LEN
from buch_replay_utils import BUCH_DERIV, BUCH_SUBJS, REST_LABELS, TARGETS, TSCLS, tscl_to_ms
from buch_stats_utils import (cluster_bars, contrast_stats, duration_axis, lag_ms_axis, load_null, load_rates,
                              null_handles, null_pvalues, plot_null_curves, rate_curve, signflip_thresholds, summarise)
from replay_common.stats import ALPHA
from replay_common.utils import ensured

subjects = BUCH_SUBJS
suffix = '_zca'
x_unit = 'category'  # x axis: 'category' (durations evenly spaced, as in the paper's Figure 2B), or linear in ms with the
# 'lag' between successive keys (duration / SEQ_LEN) or the total replay 'duration'

data_dir = BUCH_DERIV / 'replay'
out_dir = ensured(data_dir / 'group')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

n_perms = 10000
pre_color = "#81A684"
post_color = "#57886C"
inter_color = "#466060"
target_colors = {'forward': "#5995ED", 'reverse': "#FD6467", 'control': 'grey'}
target_markers = {'forward': 'o', 'reverse': '^', 'control': 's'}

# (n_subjects, rest, target, duration), rest and target ordered as REST_LABELS and TARGETS
rates, found = load_rates([data_dir / subject / 'data' / f'replay{suffix}.npz' for subject in subjects])
found_subjects = [subjects[i] for i in found]
print(f"n = {len(found_subjects)}, missing {sorted(set(subjects) - set(found_subjects))}")
durations = tscl_to_ms(TSCLS)
x = np.arange(len(durations))
lags = durations / SEQ_LEN  # lag between successive keys (ms)
assert x_unit in ('category', 'lag', 'duration'), x_unit
xval = lags if x_unit == 'lag' else durations  # ms values of the lags or durations, for the printed spans
xpos = x if x_unit == 'category' else xval  # x positions: duration indices, or ms
x_pad = {'category': .4, 'lag': 2.5, 'duration': 2.5 * SEQ_LEN}[x_unit]  # half-width added to the cluster bars
x_label = 'Lag (s)' if x_unit == 'lag' else 'Replay duration (ms)'
x_scale = 1000 if x_unit == 'lag' else 1  # tick labels: lags in s, durations in ms
x_ticks = (50, 250, 1000)  # labelled durations (ms) of the categorical axis
x_tag = {'category': '-category', 'lag': '', 'duration': '-duration'}[x_unit]  # in the figure names, so all versions can coexist
pre, inter, post = (REST_LABELS.index(label) for label in REST_LABELS)
fwd, ctl = list(TARGETS).index('forward'), list(TARGETS).index('control')
# (n_subjects, n_null, rest, target, duration), or None if not computed
nulls = {kind: load_null([data_dir / subject / 'data' / f'{kind}-rest{suffix}.pkl' for subject in found_subjects])
         for kind in ['dummy', 'shift']}
# subjects (indices in found_subjects) of each null, which can be computed for a subset only
null_subjects = {kind: [k for k, subject in enumerate(found_subjects) if (data_dir / subject / 'data' / f'{kind}-rest{suffix}.pkl').exists()]
                 for kind in nulls}

pre_fwd = rates[:, pre, fwd]  # (n_subjects, duration), reference of the inter-practice and post-task rests

def raw_and_contrast(i):
    """Forward rate of rest i (plotted raw), its nulls (raw), and its difference with the pre-task rest, subject by
    subject (the contrast the sign-flip tests are run on)."""
    nulls_i = {kind: None if null is None else null[:, :, i, fwd] for kind, null in nulls.items()}
    return rates[:, i, fwd], nulls_i, rates[:, i, fwd] - pre_fwd

def x_axis(ax):
    """Durations evenly spaced and labelled in ms (as in Figure 2B), or a linear axis in ms."""
    if x_unit == 'category':
        duration_axis(ax, durations, label=x_label)
        # a few horizontal labels only, a minor tick at every duration
        ax.set_xticks([int(np.flatnonzero(np.isclose(durations, t))[0]) for t in x_ticks], [f'{t:g}' for t in x_ticks],
                      rotation=0)
        ax.set_xticks(x, minor=True)
    else:
        lag_ms_axis(ax, x_label, x_scale)

def pre_background(ax):
    """Group mean of the pre-task forward rate, smoothed as rate_curve, dashed grey in the background."""
    xf = np.linspace(xpos[0], xpos[-1], 400)
    ax.plot(xf, PchipInterpolator(xpos, np.nanmean(pre_fwd, 0))(xf), color='0.5', ls='--', lw=1.2, zorder=0)

def signed_cluster_bars(ax, clusters, y_pos, y_neg, color):
    """Significant clusters above the curves when positive, below when negative (two-sided test)."""
    cluster_bars(ax, [cl for cl in clusters if cl['mass'] > 0], y_pos, color, x=xpos, pad=x_pad)
    cluster_bars(ax, [cl for cl in clusters if cl['mass'] < 0], y_neg, color, x=xpos, pad=x_pad)

# --- forward replay, inter-practice and post-task rests (raw), pre-task mean in the background,
# clusters of the difference with the pre-task rest ---
periods = [('inter', inter_color), ('post', post_color)]
fig, ax = plt.subplots(figsize=(7, 3), layout='tight')
ax.axhline(0, color='0.6', lw=.8)
pre_background(ax)
null_drawn, stats_out = set(), dict()
for period, color in periods:
    i = REST_LABELS.index(period)
    raw, period_nulls, sx = raw_and_contrast(i)
    rate_curve(ax, raw, color, label=period.capitalize(), x=xpos)
    curves = plot_null_curves(ax, xpos, period_nulls, lw=1, color=color)
    null_drawn.update(curves)
    for kind, curve in curves.items():
        pvals = null_pvalues(np.nanmean(raw, 0), period_nulls[kind])
        print(f"  {period:6s} forward > {kind} 95th (pointwise p < .05) at: "
              + (", ".join(f"{d:.0f}" for d in xval[pvals < ALPHA]) or "none") + " ms")
    stats_out[f'{period} - pre'] = contrast_stats(sx, n_perms)
print(summarise(stats_out, f"forward{suffix}", xval))
for contrast, s in stats_out.items():
    print(f"  {contrast}:" + signflip_thresholds(s)[1:])
lo, hi = ax.get_ylim()
step = (hi - lo) * 0.04
for k, (period, color) in enumerate(periods):
    signed_cluster_bars(ax, stats_out[f'{period} - pre']['clusters'], hi + step * (k + 1), lo - step * (k + 1), color)
ax.set_ylim(lo - step * (len(periods) + 1), hi + step * (len(periods) + 1))
x_axis(ax)
ax.set_ylabel('Replays per second', fontstyle='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
handles = [plt.Line2D([], [], color=color, lw=1.8, label=period.capitalize()) for period, color in periods]
handles.append(plt.Line2D([], [], color='0.5', lw=1.2, ls='--', label='Pre (mean)'))
handles += null_handles(sorted(null_drawn), lw=1, color='0.3')
handles.append(plt.Line2D([], [], color='0.3', lw=4, label='vs pre, cluster p < .05'))
ax.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
fig.savefig(out_dir / f'inter-post{suffix}{x_tag}.pdf', dpi=150, bbox_inches='tight', transparent=True)

# --- forward replay, one panel per rest period, all raw rates: pre-task without stats, post-task and inter-practice
# with the pre-task mean in the background and the clusters of their difference with the pre-task rest ---
rev = list(TARGETS).index('reverse')
panel_periods = [('pre', pre_color), ('post', post_color), ('inter', inter_color)]
fig, axes = plt.subplots(1, len(panel_periods), figsize=(8, 3), sharex=True, sharey=True, layout='constrained')
# axes[2].sharey(axes[1])  # the two baselined panels on the same scale, the raw pre-task panel on its own
panel_stats = dict()
for ax, (period, color) in zip(axes, panel_periods):
    i = REST_LABELS.index(period)
    if period == 'pre':
        rate_curve(ax, rates[:, i, fwd], color, label=period.capitalize(), x=xpos)
        # plot_null_curves(ax, xpos, {kind: None if null is None else null[:, :, i, fwd] for kind, null in nulls.items()}, lw=1)
        ax.axhline(0, color='0.6', lw=.8)
        # panel_stats[period] = {'forward - reverse': contrast_stats(rates[:, i, fwd] - rates[:, i, rev], n_perms)}
        panel_stats[period] = None  # no stats for the raw pre-task panel, only for post and inter
    else:
        raw, _, sx = raw_and_contrast(i)
        ax.axhline(0, color='0.6', lw=.8)
        pre_background(ax)
        rate_curve(ax, raw, color, label=period.capitalize(), x=xpos)
        panel_stats[period] = {f'{period} - pre': contrast_stats(sx, n_perms)}  # tested on the pre-baselined rates
    if panel_stats[period]:
        print(summarise(panel_stats[period], f"{period}{suffix}", xval))
        print(signflip_thresholds(panel_stats[period][f'{period} - pre']))
    x_axis(ax)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
# pre-task panel, unchanged
for ax in axes:
    ax.set_ylim(-0.6, 1.5)
lo, hi = axes[0].get_ylim()
step = (hi - lo) * 0.045
# cluster_bars(axes[0], panel_stats['pre']['forward - reverse']['clusters'], hi + step, pre_color, x=xpos, pad=x_pad)
# axes[0].set_ylim(lo, 1.5)
axes[0].set_yticklabels([])
# post and inter panels (shared y axis, set after plotting both)
lo, hi = axes[1].get_ylim()
step = (hi - lo) * 0.045
for ax, (period, color) in zip(axes[1:], panel_periods[1:]):
    signed_cluster_bars(ax, panel_stats[period][f'{period} - pre']['clusters'], lo + (step*2), lo + step, 'k')
    ax.legend(handles=[plt.Line2D([], [], color='0.5', lw=1.2, ls='--', label='Pre')],
              frameon=False, loc='upper right', fontsize=9)
# axes[1].set_ylim(lo - step * 2, hi + step * 2)
# axes[1].set_ylabel(r'$\Delta$ vs pre-task rest', fontstyle='italic')
# axes[-1].set_yticklabels([])
# axes[2].sharey(axes[1])  # the two baselined panels on the same scale, the raw pre-task panel on its own
fig.savefig(out_dir / f'pre-inter-post-panels-{suffix}{x_tag}.pdf', dpi=150, bbox_inches='tight', transparent=True)
