"""Group figure of the training time sweep of params_sweep/sweep_train_time.py, with the state-permutation cluster tests
of tdlm_stats.py (Liu version of plots/plot_train_time.py).

python plots/plot_train_time_liu.py
"""
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import load_params, participants
from replay_common.plotting import contour_mask, dot_mask
from replay_common.stats import state_perm_seq_cluster_stats

# parameters and output folders of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params()

threshold = 0.05  # p-value threshold of the cluster tests (cluster-forming and cluster-level)
lag_ms = 10  # duration of one lag (100 Hz)
data_dir = path_stats / 'params_sweep'
out_dir = path_outputs / 'params_sweep'
out_dir.mkdir(parents=True, exist_ok=True)

# sweeps[participant] = dict(train_times, seq), seq[period] = (fwd, bkw), each (n_train_times, n_perms, n_lags), row 0
# of the perm axis being the real transition matrix (from sweep_train_time.py)
sweeps, failed = dict(), []
for participant in participants:
    try:
        with open(data_dir / f'{participant}_train_time.pkl', 'rb') as f:
            sweeps[participant] = pickle.load(f)
    except FileNotFoundError:
        failed.append(participant)
if failed:
    print(f"missing {failed}")
if not sweeps:
    raise SystemExit(f"No <participant>_train_time.pkl in {data_dir}: run params_sweep/sweep_train_time.py first")

train_times = next(iter(sweeps.values()))['train_times']  # ms
assert all(np.array_equal(res['train_times'], train_times) for res in sweeps.values()), "training times differ across participants"

# per period, fwd - bkw sequenceness (n_subjects, n_perms, n_train_times, n_lags), row 0 of the perm axis being the real
# transition matrix, without lag 0 (nan for every subject)
period_keys = {'play': 'concat', 'pre': 'pre_rest', 'post': 'post_rest'}
seq = {period: np.array([res['seq'][key][0] - res['seq'][key][1] for res in sweeps.values()
                         if key in res['seq']]).transpose(0, 2, 1, 3)[..., 1:]
       for period, key in period_keys.items()}
lags = np.arange(1, seq['play'].shape[-1] + 1) * lag_ms

def group_matrix(period):
    ''' Mean fwd - bkw sequenceness across subjects, (n_train_times, n_lags), and the 95th percentile of the state permutations
    per training time, (n_train_times,): max |group mean| over lags per permutation, as in plot_replay.py.
    Also returns the per-subject fwd - bkw sequenceness, (n_subjects, n_perms, n_train_times, n_lags), row 0 of the perm
    axis being the real transition matrix, for state_perm_seq_cluster_stats (all permutations).
    Last, the family-wise 95th percentile threshold, a scalar: max |group mean| over both training times and lags per
    permutation, so a cell above it is significant corrected for multiple comparisons over the whole matrix.'''
    diff = seq[period]  # (n_subjects, n_perms, n_train_times, n_lags)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(diff[:, 0], axis=0)  # row 0 is the real transition matrix
        perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:], axis=0)), axis=-1)  # (n_perms - 1, n_train_times)
    thresh_95 = np.quantile(perm_maxes, 0.95, axis=0)
    thresh_fwe = np.quantile(np.nanmax(perm_maxes, axis=1), 0.95)  # max over training times too -> scalar
    return mean, thresh_95, len(diff), diff, thresh_fwe

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

panel_periods = ['play', 'pre', 'post']

results = {period: group_matrix(period) for period in panel_periods}

sig_color  = "#1a9850"
sig_color  = "#7189FF"

# one colour scale for every panel, symmetric around 0
vmax = max(np.nanmax(np.abs(results[period][0])) for period in panel_periods)

# cell edges, each cell centred on its training time and lag
dlag = lags[1] - lags[0]
dtime = train_times[1] - train_times[0] if len(train_times) > 1 else 10
lag_edges = np.append(lags - dlag / 2, lags[-1] + dlag / 2) / 1000  # s, for the x-axis
time_edges = np.append(train_times - dtime / 2, train_times[-1] + dtime / 2)

# state-permutation cluster test (replay_common.stats.state_perm_seq_cluster_stats) on (n_subjects, n_perms,
# n_train_times, n_lags), row 0 of the perm axis being the real transition matrix. Statistic per cell: group-mean
# sequenceness.
# Cells thresholded on their state-permutation p corrected over lags (cluster_threshold='maxlag': the statistic against
# the max over lags of every row, per training time, the 95th percentile rule), cluster mass = sum of the statistic,
# rows reproducing the real structure or its reverse removed from the null, ties within a tolerance; corrected for
# multiple comparisons over training times and lags, unlike the per-training-time 95th percentile
perm_test = {period: state_perm_seq_cluster_stats(results[period][3], threshold, cluster_threshold='maxlag', lag_axis=-1)
             for period in panel_periods}
for period, res in perm_test.items():
    if res['removed']:
        print(f"{period}: state_perm_seq_cluster_stats removed perm rows {res['removed']} (real structure or its "
              f"reverse), {res['n_perms']} rows left")

def print_clusters(name, period, p_map):
    ''' One line per significant cluster of the p-value map (n_train_times, n_lags), clusters being connected cells
    sharing a p-value (two clusters with the same p are kept apart, unlike a grouping by p-value alone). '''
    for pval in np.unique(p_map[p_map < threshold]):
        labels, n_clu = ndimage.label(p_map == pval)
        for k in range(1, n_clu + 1):
            itime, ilag = np.where(labels == k)
            print(f"{period}: {name} cluster p = {pval:.4f}, train times {train_times[itime].min()}-"
                  f"{train_times[itime].max()} ms, lags {lags[ilag].min()}-{lags[ilag].max()} ms")

# one matrix per period: training time in y, lag in x, sequenceness in colour
# significant state-permutation clusters (p < threshold) are contoured in green, cells above the uncorrected 95th
# permutation threshold of their training time (max over lags only) marked by a black dot
fig, axes = plt.subplots(1, len(panel_periods), figsize=(12, 2.5), sharex=True, sharey=True, layout='constrained')
for ax, period in zip(axes, panel_periods):
    mat, thresh_95, n, _, _ = results[period]
    im = ax.pcolormesh(lag_edges, time_edges, mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='flat')
    sig = perm_test[period]['p_cluster'] < threshold
    contour_mask(ax, sig, lag_edges, time_edges, colors=sig_color, linewidths=2, halo=False, zorder=10)
    print_clusters("state-perm (mean)", period, perm_test[period]['p_cluster'])
    with np.errstate(invalid='ignore'):
        sig_95 = np.abs(mat) > thresh_95[:, None]
    dot_mask(ax, sig_95, lag_edges, time_edges, s=10, c='black', edgecolors='white', linewidths=0.4, zorder=15)
    for itime, ilag in zip(*np.where(sig_95)):
        print(f"{period}: uncorrected 95th, train time {train_times[itime]} ms, lag {lags[ilag]} ms, "
              f"{mat[itime, ilag]:+.4f} (perm 95th {thresh_95[itime]:.4f})")
    # ax.set_title(f"{period.capitalize()} (n = {n})")
    ax.set_xlabel('Lag (s)', fontstyle='italic')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
axes[0].set_ylabel('Training time (ms)', fontstyle='italic')
cb = fig.colorbar(im, ax=axes, location='right', shrink=1, pad=0.01)
cb.set_label('Sequenceness', rotation=270, va='bottom')  # read top to bottom, facing the colour bar
cb.outline.set_visible(False)
fig.savefig(out_dir / 'train-time-matrix-liu.pdf', dpi=150, bbox_inches='tight', transparent=True)

# legend only, same marks as the matrices, as its own small figure
handles = [Line2D([], [], color='black', marker='o', ms=4, mec='white', mew=0.4, ls='',
                  label='Above the 95th percentile of state permutations\n(peak over lags, per training time, uncorrected)'),
           Line2D([], [], color=sig_color, lw=1.5, label=f'State-permutation cluster ($p$ < {threshold})')]
fig_leg = plt.figure(figsize=(4, 1), layout='tight')
fig_leg.legend(handles=handles, loc='center', fontsize=12, frameon=False)
fig_leg.savefig(out_dir / 'train-time-matrix-liu-legend.pdf', bbox_inches='tight', transparent=True)
