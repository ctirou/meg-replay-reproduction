"""Fig. 6c: training time x lag maps of sweep_train_time.py, with the state-permutation thresholds and cluster test.
"""
import sys
from pathlib import Path
import numpy as np
import pickle
import warnings
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of visuomotor/
from config import BIDS, SESS, SUBJS
from replay_common.plotting import contour_mask, dot_mask
from replay_common.stats import state_perm_seq_cluster_stats
from replay_common.utils import ensured

subjects = SUBJS
sessions = SESS

session = sessions[0]
jobs = -1
threshold = 0.05  # p-value threshold of the cluster tests (cluster-forming and cluster-level)
data_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep')
out_dir = ensured(data_dir / 'group')

# sweeps[subject] = dict(train_times, seq), seq[period] = (sf, sb), each (n_train_times, n_perms, n_lags), row 0 of the perm
# axis being the real transition matrix; inter is the sequence breaks concatenated in time, play the reordered task data
# (from sweep_train_time.py)
sweeps, failed = dict(), []
for subject in subjects:
    try:
        with open(data_dir / subject / 'data' / f'train-time-{session}.pkl', 'rb') as f:
            sweeps[subject] = pickle.load(f)
    except FileNotFoundError:
        failed.append(subject)
if failed:
    print(f"S{int(session)}: missing {failed}")

train_times = next(iter(sweeps.values()))['train_times']
assert all(np.array_equal(res['train_times'], train_times) for res in sweeps.values()), "training times differ across subjects"

def group_matrix(period):
    ''' Mean fwd - bkw sequenceness across subjects, (n_train_times, n_lags), and the 95th percentile of the state permutations
    per training time, (n_train_times,): max |group mean| over lags per permutation (lag 0 excluded), as in plot_replay.py.
    Also returns the per-subject fwd - bkw sequenceness, (n_subjects, n_train_times, n_perms, n_lags), row 0 of the perm axis
    being the real transition matrix, for gat_stats (real only) and state_perm_seq_cluster_stats (all permutations).
    Last, the family-wise 95th percentile threshold, a scalar: max |group mean| over both training times and lags per
    permutation, so a cell above it is significant corrected for multiple comparisons over the whole matrix.'''
    diff = np.array([res['seq'][period][0] - res['seq'][period][1] for res in sweeps.values()
                     if period in res['seq']])  # (n_subjects, n_train_times, n_perms, n_lags); sub-02 has no pre/post rest in session 01
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # lag 0 is nan for every subject
        mean = np.nanmean(diff[:, :, 0], axis=0)  # row 0 is the real transition matrix
    perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, :, 1:, 1:], axis=0)), axis=-1)  # (n_train_times, n_perms - 1)
    thresh_95 = np.quantile(perm_maxes, 0.95, axis=-1)
    thresh_fwe = np.quantile(np.nanmax(perm_maxes, axis=0), 0.95)  # max over training times too, (n_perms - 1,) -> scalar
    return mean, thresh_95, len(diff), diff, thresh_fwe

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

panel_periods = ['play', 'pre', 'post', 'inter']

results = {period: group_matrix(period) for period in panel_periods}
n_lags = results[panel_periods[0]][0].shape[-1]
lags = np.arange(n_lags) * 10  # ms
# lag 0 is undefined (nan) in TDLM, left out of the matrix
lag_slice = slice(1, None)

sig_color  = "#1a9850"
sig_color  = "#7189FF"

# one colour scale for every panel, symmetric around 0
vmax = max(np.nanmax(np.abs(results[period][0][:, lag_slice])) for period in panel_periods)

# cell edges, each cell centred on its training time and lag
dlag = lags[1] - lags[0]
dtime = train_times[1] - train_times[0] if len(train_times) > 1 else 10
lag_edges = np.append(lags[lag_slice] - dlag / 2, lags[-1] + dlag / 2) / 1000  # s, for the x-axis
time_edges = np.append(train_times - dtime / 2, train_times[-1] + dtime / 2)

# cluster-based permutation test across subjects (gat_stats of base.py in slearn) on the real fwd - bkw sequenceness, lag 0 excluded
# pvals = {period: gat_stats(results[period][3][:, :, 0, lag_slice], jobs) for period in panel_periods}
# state-permutation cluster test (replay_common/stats.py) on (n_subjects, n_perms, n_train_times, n_lags - 1), row 0 of the perm axis
# being the real transition matrix, lag 0 excluded (state_perm_seq_cluster_stats). Statistic per cell: group-mean
# sequenceness across subjects.
# Cells thresholded on their state-permutation p corrected over lags (cluster_threshold='maxlag': the statistic against
# the max over lags of every row, per training time, the 95th percentile rule), cluster mass = sum of the mean,
# rows reproducing the real structure or its reverse removed from the null, ties within a tolerance; corrected for
# multiple comparisons over training times and lags, unlike the per-training-time 95th percentile
perm_input = {period: results[period][3][..., lag_slice].transpose(0, 2, 1, 3) for period in panel_periods}
perm_test = {period: state_perm_seq_cluster_stats(perm_input[period], threshold, cluster_threshold='maxlag', lag_axis=-1)
             for period in panel_periods}
for period, res in perm_test.items():
    if res['removed']:
        print(f"{period}-S{int(session)}: state_perm_seq_cluster_stats removed perm rows {res['removed']} (real structure or its "
              f"reverse), {res['n_perms']} rows left")

def print_clusters(name, period, p_map):
    ''' One line per significant cluster of the p-value map (n_train_times, n_lags - 1), clusters being connected cells
    sharing a p-value (two clusters with the same p are kept apart, unlike a grouping by p-value alone). '''
    for pval in np.unique(p_map[p_map < threshold]):
        labels, n_clu = ndimage.label(p_map == pval)
        for k in range(1, n_clu + 1):
            itime, ilag = np.where(labels == k)
            print(f"{period}-S{int(session)}: {name} cluster p = {pval:.4f}, train times {train_times[itime].min()}-"
                  f"{train_times[itime].max()} ms, lags {lags[lag_slice][ilag].min()}-{lags[lag_slice][ilag].max()} ms")

# one matrix per period: training time in y, lag in x, sequenceness in colour
# significant state-permutation clusters (p < threshold) are contoured in blue, cells above the uncorrected 95th
# permutation threshold of their training time (max over lags only) marked by a black dot
fig, axes = plt.subplots(1, len(panel_periods), figsize=(12, 2.5), sharex=True, sharey=True, layout='constrained')
for ax, period in zip(axes, panel_periods):
    mean, thresh_95, n, _, _ = results[period]
    mat = mean[:, lag_slice]
    im = ax.pcolormesh(lag_edges, time_edges, mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='flat')
    sig = perm_test[period]['p_cluster'] < threshold
    contour_mask(ax, sig, lag_edges, time_edges, colors=sig_color, linewidths=2, halo=False, zorder=10)
    print_clusters("state-perm (mean)", period, perm_test[period]['p_cluster'])
    # sig_clu = pvals[period] < threshold
    # contour_mask(ax, sig_clu, lag_edges, time_edges, inset=0.25, colors='#E7298A', linewidths=1.5, halo=False, zorder=12)
    # for pval in np.unique(pvals[period][sig_clu]):
    #     cells = np.where(pvals[period] == pval)
    #     print(f"{period}-S{int(session)}: gat_stats cluster p = {pval:.4f}, train times {train_times[cells[0]].min()}-"
    #           f"{train_times[cells[0]].max()} ms, lags {lags[lag_slice][cells[1]].min()}-{lags[lag_slice][cells[1]].max()} ms")
    with np.errstate(invalid='ignore'):
        sig_95 = np.abs(mat) > thresh_95[:, None]
    dot_mask(ax, sig_95, lag_edges, time_edges, s=10, c='black', edgecolors='white', linewidths=0.4, zorder=15)
    for itime, ilag in zip(*np.where(sig_95)):
        print(f"{period}-S{int(session)}: uncorrected 95th, train time {train_times[itime]} ms, lag {lags[lag_slice][ilag]} ms, "
              f"{mat[itime, ilag]:+.4f} (perm 95th {thresh_95[itime]:.4f})")
    # ax.set_title(f"{period.capitalize()} (n = {n})")
    ax.set_xlabel('Lag (s)', fontstyle='italic')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
axes[0].set_ylabel('Training time (ms)', fontstyle='italic')
cb = fig.colorbar(im, ax=axes, location='right', shrink=1, pad=0.01)
cb.set_label('Sequenceness', rotation=270, va='bottom')  # read top to bottom, facing the colour bar
cb.outline.set_visible(False)
fig.savefig(out_dir / f'train-time-matrix-{session}.pdf', dpi=150, bbox_inches='tight', transparent=True)

# legend only, same marks as the matrices, as its own small figure
handles = [Line2D([], [], color='black', marker='o', ms=4, mec='white', mew=0.4, ls='',
                  label='Above the 95th percentile of state permutations\n(peak over lags, per training time, uncorrected)'),
           Line2D([], [], color=sig_color, lw=2, label=f'State-permutation cluster ($p$ < {threshold})')]
fig_leg = plt.figure(figsize=(4, 1), layout='tight')
fig_leg.legend(handles=handles, loc='center', fontsize=12, frameon=False)
fig_leg.savefig(out_dir / f'train-time-matrix-{session}-legend.pdf', bbox_inches='tight', transparent=True)
