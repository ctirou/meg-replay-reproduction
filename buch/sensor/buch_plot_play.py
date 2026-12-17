"""Fig. 2b (Buch): forward detection rates of the play data (buch_play.py, stacked 200-ms keypress segments), with
the sign-flip clusters of the play - pre-task rest contrast (play-stacked-forward-{suffix}{x_tag}.pdf).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

from buch_base import SEQ_LEN
from buch_replay_utils import BUCH_DERIV, BUCH_SUBJS, PLAY_CONDS, REST_LABELS, TARGETS, TSCLS, tscl_to_ms
from buch_stats_utils import (cluster_bars, contrast_stats, duration_axis, lag_ms_axis, load_null, load_rates,
                              rate_curve, signflip_thresholds, summarise)
from replay_common.utils import ensured

subjects = BUCH_SUBJS
suffix = '_zca'
x_unit = 'category'  # x axis: 'category' (durations evenly spaced, as in the paper's Figure 2B), or linear in ms with the
# 'lag' between successive keys (duration / SEQ_LEN) or the total replay 'duration'

data_dir = BUCH_DERIV / 'play' / 'data'
out_dir = ensured(BUCH_DERIV / 'play' / 'group')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

n_perms = 10000
target_colors = {'forward': "#FD6467", 'reverse': "#5995ED", 'control': 'grey'}
target_markers = {'forward': 'o', 'reverse': '^', 'control': 's'}

# (n_subjects, condition, target, duration), condition and target ordered as PLAY_CONDS and TARGETS
rates, found = load_rates([data_dir / f'{subject}_play{suffix}.npz' for subject in subjects])
found_subjects = [subjects[i] for i in found]
assert found_subjects, f"no {data_dir}/*_play{suffix}.npz file found, run buch_play.py first"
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
fwd, ctl = list(TARGETS).index('forward'), list(TARGETS).index('control')
# (n_subjects, n_null, condition, target, duration), or None if not computed
nulls = {kind: load_null([data_dir / f'{subject}_play{suffix}_{kind}.pkl' for subject in found_subjects])
         for kind in ['dummy', 'shift']}
# subjects (indices in found_subjects) of each null, which can be computed for a subset only
null_subjects = {kind: [k for k, subject in enumerate(found_subjects) if (data_dir / f'{subject}_play{suffix}_{kind}.pkl').exists()]
                 for kind in nulls}

# forward rate of the pre-task rest of the same subjects, the baseline of the play rates
pre_rates, pre_found = load_rates([BUCH_DERIV / 'replay' / subject / 'data' / f'replay{suffix}.npz' for subject in found_subjects])
assert len(pre_found) == len(found_subjects), "pre-task rest rates missing for some play subjects"
pre_fwd = pre_rates[:, REST_LABELS.index('pre'), fwd]  # (n_subjects, duration)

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

# --- forward only, raw play rates with the pre-task mean in the background, clusters of play - pre (subject by subject) ---
# for c, cond in enumerate(PLAY_CONDS):
c, cond = 1, PLAY_CONDS[1]
fwd_raw = rates[:, c, fwd]  # plotted
fwd_base = fwd_raw - pre_fwd  # tested: paired play - pre contrast
# raw nulls, compared with the raw rates
fwd_nulls = {kind: None if null is None else null[:, :, c, fwd] for kind, null in nulls.items()}
fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
ax.axhline(0, color='0.6', lw=.8)
pre_background(ax)
rate_curve(ax, fwd_raw, target_colors['forward'], label='Forward', x=xpos)
# curves = plot_null_curves(ax, xpos, fwd_nulls, lw=1)
stats_out = {'forward - pre': contrast_stats(fwd_base, n_perms)}
print(f"\n### {cond}, forward - pre-task rest ###")
print(summarise(stats_out, f"{cond}{suffix}", xval))
print(signflip_thresholds(stats_out['forward - pre']))
# for kind, curve in curves.items():
#     pvals = null_pvalues(np.nanmean(fwd_raw, 0), fwd_nulls[kind])
#     print(f"  forward > {kind} 95th (pointwise p < .05) at: " + (", ".join(f"{d:.0f}" for d in xval[pvals < ALPHA]) or "none") + " ms")
ax.set_ylim(-0.6, 1.5)  # as the rest panels of buch_plot_replay.py
lo, hi = ax.get_ylim()
step = (hi - lo) * 0.045
# ax.set_ylim(lo - step * 2, hi + step * 2)
signed_cluster_bars(ax, stats_out['forward - pre']['clusters'], lo + (step*2), lo + step, 'k')
x_axis(ax)
ax.set_ylabel(r'$\Delta$ forward detections / s' + '\n(play - pre-task rest)', fontstyle='italic')
ax.set_ylabel('Forward detections', fontstyle='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(handles=[plt.Line2D([], [], color='0.5', lw=1.2, ls='--', label='Pre')],
          frameon=False, loc='upper right', fontsize=9)
# handles = [plt.Line2D([], [], color=target_colors['forward'], marker=target_markers['forward'], lw=1.8, label='Forward')]
# handles += null_handles(list(curves))
# handles.append(plt.Line2D([], [], color='k', lw=4, label='vs pre-task rest,\ncluster p < .05'))
# ax.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
fig.savefig(out_dir / f'play-{cond}-forward-{suffix}{x_tag}.pdf', dpi=150, bbox_inches='tight', transparent=True)