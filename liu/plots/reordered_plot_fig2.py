"""Group sequenceness of the reordered localizer ("play"), with its nulls, for figure 1.

Reads, for every participant in config.participants, from the stats folder of the analysis:
    {subject}_sequenceness_reord_{analysis}.pkl   03_replay.py
        dict(fwd=, bkw=), each (n_shuf, max_lag + 1), row 0 the real transition matrix
    {subject}_play_dummy_{analysis}.pkl           04a_null_dummy_clf.py
    {subject}_play_shift_{analysis}.pkl           04b_null_circular_shift.py
        dict(fwd=, bkw=), each (n_null, max_lag + 1), real transition matrix only, not de-biased

Both nulls are computed for each analysis, the same way as the real curves ('concat': folds
concatenated, then TDLM once; 'avg': TDLM on each fold, then averaged). Missing nulls are left out of the figure.
Run from anywhere: python plots/reordered_plot_fig2.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import load_params, participants, run_reordered
from replay_common.plotting import NULL_STYLES, null_handles, plot_null_lines
from replay_common.stats import ALPHA, cluster_signflip, load_null, signflip_maxt, summarise

if not run_reordered:
    raise SystemExit("The reordered localizer is not analysed (run_reordered in config.py)")

P, data_dir, out_dir = load_params()
subjects = participants

# 'concat': TDLM once on all held-out folds concatenated
# 'avg': TDLM on each fold, then averaged
analysis = 'concat'
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

n_perms = 10000
color = "#FD6467"

sfreq = 100  # Hz, one lag = 10 ms
# fixed y limits, taken from the original figure: check that the curve and thresholds fit
ylim = (-0.04, 0.04)

# (n_subjects, n_perms, n_lags)
seqs = [pickle.load(open(data_dir / f"{subject}_sequenceness_reord_{analysis}.pkl", "rb")) for subject in subjects]
sf = np.array([seq['fwd'] for seq in seqs])
sb = np.array([seq['bkw'] for seq in seqs])

fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
if ylim is not None:
    ax.set_ylim(*ylim)
sx = sf[:, 0] - sb[:, 0]  # row 0 is the real transition matrix
times = np.arange(sx.shape[-1]) / sfreq
maxt = signflip_maxt(sx, n_perms=n_perms)
clusters, _, t_thresh = cluster_signflip(sx, n_perms=n_perms)
stats_out = dict(maxt=maxt, clusters=clusters, t_thresh=t_thresh)
# 95th percentile of the state permutations (rows 1:): max |group mean| over lags per permutation (lag 0 excluded)
diff = sf - sb  # (n_subjects, n_perms, n_lags)
perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:, 1:], axis=0)), axis=-1)
thresh_95 = np.quantile(perm_maxes, 0.95)
ax.axhline(thresh_95, linewidth=1.5, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
ax.axhline(-thresh_95, linewidth=1.5, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
# 95th percentile of the dummy classifiers and circular shifts, same statistic
nulls = {kind: load_null([data_dir / f"{subject}_play_{kind}_{analysis}.pkl" for subject in subjects])
         for kind in ['dummy', 'shift']}
null_threshs = plot_null_lines(ax, nulls)
ax.axhline(0, color='0.6', lw=.8)
ax.plot(times, maxt['mean'], color=color, lw=1.8)
ax.fill_between(times, maxt['mean'] - maxt['se'], maxt['mean'] + maxt['se'],
                color=color, alpha=.25, lw=0)
ax.set_ylabel('Sequenceness', fontstyle='italic')
ax.set_xlabel('Lag (s)', fontstyle='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
print(f"\n### play ({analysis}) STATS ###\n")
print(summarise({'fwd-bkw': stats_out}, f"play-{analysis}", sfreq=sfreq))
print(f"  95th: perm {thresh_95:.4f}" + "".join(f", {kind} {t:.4f} (n = {len(nulls[kind][0])} subjects)"
                                             for kind, t in null_threshs.items()))

# significant sign-flip clusters as a bar under the curve, covering their lags +/- half a lag step
lo, hi = ax.get_ylim()
step = (hi - lo) * 0.045
for cl in clusters:
    if cl['pvalue'] < ALPHA:
        ax.plot([times[cl['first']] - 0.5 / sfreq, times[cl['last']] + 0.5 / sfreq], [lo + step] * 2,
                color='k', lw=4, solid_capstyle='butt')
# ax.set_ylim(lo - step * 1.5, hi)

handles = [plt.Line2D([], [], color='k', lw=4, label='Sign-flip')]
handles += null_handles(['perm'] + list(null_threshs))
# ax.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
# ax.legend(handles=handles, loc='upper right', fontsize=9, frameon=True, framealpha=0.9, facecolor='#EBEBEB', linewidth=0)
fig.savefig(out_dir / f'play-{analysis}.pdf', dpi=150, bbox_inches='tight', transparent=True)

# # legend only, same handles and style, as its own small figure
# fig_leg = plt.figure(figsize=(2, 1.2), layout='tight')
# fig_leg.legend(handles=handles, loc='center', fontsize=14, frameon=False)
# fig_leg.savefig(out_dir / f'play-{analysis}-legend.pdf', bbox_inches='tight', transparent=True)
