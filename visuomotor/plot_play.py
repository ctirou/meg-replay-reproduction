"""Fig. 2b (visuomotor): sequenceness of the play data (play.py), with the three null thresholds (state
permutations, stats_dummy.py, stats_circular.py).
"""
import numpy as np
import pickle
import matplotlib.pyplot as plt

from config import BIDS, SESS, SUBJS
from replay_common.plotting import NULL_STYLES, null_handles, plot_null_lines
from replay_common.stats import ALPHA, cluster_signflip, load_null, signflip_maxt, signflip_thresholds, summarise
from replay_common.utils import ensured

subjects = SUBJS
sessions = SESS
seq_train = False # True for the classifiers trained on sequence blocks (play.py with seq_train = True)
out_data_type = 'play' if not seq_train else 'play_seq_trained'

data_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / 'data')

out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / 'group')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

n_perms = 10000
# color = "#ED6A5A"
# color = "#F96E46"
# color = "#DD7373"
color = "#FD6467"
ymin = -0.05 if not seq_train else -0.07
ymax = 0.06 if not seq_train else 0.1

# first session only for now
session = sessions[0]
# (n_subjects, n_perms, n_lags), row 0 of the perm axis being the real transition matrix
sf = np.array([pickle.load(open(data_dir / f"{subject}-{session}_play_seq_fwd.pkl", "rb")) for subject in subjects])
sb = np.array([pickle.load(open(data_dir / f"{subject}-{session}_play_seq_bkw.pkl", "rb")) for subject in subjects])

fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
ax.set_ylim(ymin, ymax)
fwd = sf[:, 0]
bkw = sb[:, 0]
sx = fwd - bkw
times = np.arange(sx.shape[-1]) * 10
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
nulls = {kind: load_null([data_dir / f"{subject}-{session}_play_{kind}.pkl" for subject in subjects])
         for kind in ['dummy', 'shift']}
null_threshs = plot_null_lines(ax, nulls)
ax.axhline(0, color='0.6', lw=.8)
ax.plot(times, maxt['mean'], color=color, lw=1.8)
ax.fill_between(times, maxt['mean'] - maxt['se'], maxt['mean'] + maxt['se'],
                color=color, alpha=.25, lw=0)
ax.set_ylabel('Sequenceness', fontstyle='italic')
ax.set_xlabel('Lag (s)', fontstyle='italic')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x / 1000:g}'))  # lags are in ms, labels in s
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# ax.grid(True, which='major', alpha=0.4, zorder=0)
# ax.minorticks_on()
# ax.grid(True, which='minor', alpha=0.1, linestyle=':', zorder=0)
print(f"\n### session {session} STATS ###\n")
print(summarise({'fwd-bkw': stats_out}, f"play-{session}"))
print(f"  95th: perm {thresh_95:.4f}, " + ", ".join(f"{kind} {t:.4f} (n = {len(nulls[kind][0])})" for kind, t in null_threshs.items()))
print(signflip_thresholds(stats_out))

# significant sign-flip clusters as a bar under the curve, covering their lags +/- half a lag step
lo, hi = ax.get_ylim()
step = (hi - lo) * 0.045
for cl in clusters:
    if cl['pvalue'] < ALPHA:
        ax.plot([times[cl['first']] - 5, times[cl['last']] + 5], [lo + step] * 2,
                color='k', lw=4, solid_capstyle='butt')
# ax.set_ylim(lo - step * 1.5, hi)

handles = [plt.Line2D([], [], color='k', lw=4, label='Sign-flip')]
handles += null_handles(['perm'] + list(null_threshs))
# ax.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
# ax.legend(handles=handles, loc='upper right', fontsize=9, frameon=True, framealpha=0.9, facecolor='#EBEBEB', linewidth=0)
fig.savefig(out_dir / f'play-avg-{session}.pdf', dpi=150, bbox_inches='tight', transparent=True)

# # legend only, same handles and style, as its own small figure
# fig_leg = plt.figure(figsize=(2, 1.2), layout='tight')
# fig_leg.legend(handles=handles, loc='center', fontsize=14, frameon=False)
# fig_leg.savefig(out_dir / f'play-avg-{session}-legend.pdf', bbox_inches='tight', transparent=True)
