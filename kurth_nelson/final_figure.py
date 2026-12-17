"""Figures 5 and 6a: Kurth-Nelson et al. (2016) dataset, after run_sessions.py.

    python final_figure.py
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import common as c
from replay_common.plotting import NULL_STYLES, contour_mask, dot_mask, null_handles
from replay_common.stats import state_perm_seq_cluster_stats

# Fig 5, fwd - bkw sequenceness with the original measure (A) and with TDLM (B), lags 10 ... 500 ms: final_figure (two
# columns) and final_figure_column (one column). Fig 6a: final_sweep_map and final_sweep_map_legend. And final_summary.txt
# A  correlation measure of Kurth-Nelson et al. (2016), L1 chosen for each subject from the other 11 (as Fig 3B)
# B  TDLM (Liu et al. 2021), per trial, 10 Hz alpha control, classifiers at sample 21, L1 = 0.006
# sweep map: TDLM (10 Hz alpha control) for classifiers trained 100 ... 300 ms after the picture event x lags 10 ... 500 ms,
# with the tests of visuomotor/parameter_sweep/plot_train_time.py (Fig 6c): state-permutation cluster test state_perm_seq_cluster_stats
# (blue), uncorrected 95th percentile of the relabellings per training time (black dots); its legend in
# final_sweep_map_legend
# tests, both corrected over the 50 lags shown:
#   black bar       sign flip of the 12 subjects (all 4096 flips), max |mean| over lags, p < .05
#   grey dash-dot   permutations: 28 relabelled transition structures, max |group mean| over lags (paper, p = .036)

out_dir = c.OUT
n_lags = 50
lags = c.LAGS[:n_lags] * 10  # ms
max_train_time = 30  # sweep map: training times up to sample 30 (300 ms)
clim = 0.025  # sweep map colour range, as in the other studies' maps
itrain = int(np.where(c.TRAIN_TIMES == c.TRAIN_SAMPLE)[0][0])
alpha = 0.05

color = "#57886C"
sec_ticks = plt.FuncFormatter(lambda x, _: f'{x / 1000:g}')  # lags are in ms, tick labels in s
perm_style = {k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'}

def load(key, index=None):
    ''' {session: trials x ...} of key in output/session*.npz, index selecting the training time (axis 1). '''
    out = dict()
    for ses in c.sessions():
        x = np.load(out_dir / f"session{ses['session']}.npz")[key]
        out[ses['session']] = x if index is None else x[:, index]
    return out

def sign_flip(x, return_null=False):
    ''' x: (n_subjects, n_lags) -> p at each lag, over all 2^n sign flips, corrected with the max |mean| over lags.
    return_null: also return the null distribution of the max |mean| over lags, one value per sign flip. '''
    signs = np.array(list(itertools.product([1, -1], repeat=len(x))))
    null = np.abs(signs @ x / len(x)).max(1)
    pval = (null[:, None] >= np.abs(x.mean(0))[None] - 1e-12).mean(0)
    return (pval, null) if return_null else pval

def spans(sig, pval):
    ''' Runs of adjacent significant lag indices, as "first-last ms (min p)". '''
    runs = [run for run in np.split(sig, np.where(np.diff(sig) > 1)[0] + 1) if len(run)]
    return ', '.join(f"{lags[r[0]]}-{lags[r[-1]]} ms (p = {pval[r].min():.4f})" for r in runs) or 'none'

# correlation measure, (n_subjects, n_l1, n_structures, n_lags): L1 chosen for each subject as the one giving the largest
# |mean| at 40 ms across the other subjects, each subject's curves normalised by their max over the relabellings
corr = c.subject_means(load('corr_l1'))
norm = np.abs(corr[:, :, 1:]).max(axis=(2, 3))
corr_40 = corr[:, :, 0, c.LAG40] / norm
choice = [np.abs(np.delete(corr_40, i, 0).mean(0)).argmax() for i in range(len(corr))]
corr = np.stack([corr[i, k] for i, k in enumerate(choice)])
# TDLM, classifiers at sample 21, (n_subjects, n_structures, n_lags), row 0 of the structure axis being the real one
tdlm = c.subject_means(load('tdlm_a10', itrain))

# per measure: group mean and se, permutation threshold (max |group mean| over the 28 relabellings and lags), sign flip p
panels = {'A': (corr, 'Correlation (Kurth-Nelson et al., 2016)'), 'B': (tdlm, 'TDLM (Liu et al., 2021)')}
results = dict()
lines = []
for key, (seq, title) in panels.items():
    seq = seq[..., :n_lags] * 1e3
    group = c.group(seq)
    pval, null = sign_flip(seq[:, 0], return_null=True)
    sig = np.where(pval < alpha)[0]
    results[key] = dict(group=group, pval=pval, sig=sig, title=title)
    lines.append(f"{key}  {title}: 40 ms {group['mean'][c.LAG40]:.2f} +- {group['sem'][c.LAG40]:.2f} x1e-3; "
                 f"sign flip p at 40 ms {pval[c.LAG40]:.3f}, lags with p < {alpha}: {lags[sig].tolist()} ms; "
                 f"permutation threshold {group['peak']:.2f}, "
                 f"lags beyond: {lags[np.abs(group['mean']) > group['peak']].tolist()} ms")
    # thresholds in the plotted units (x1e-3): sign flip = 95th percentile of the max |mean| over lags of all flips
    # (the smallest possible p is 2 / 2^n, the identity and the all-flipped tie), permutation = max of the relabellings
    lines.append(f"   thresholds (x1e-3): sign flip 95th {np.quantile(null, 1 - alpha):.2f}, permutation {group['peak']:.2f}; "
                 f"sign flip (n = {len(seq)}, {len(null)} flips): observed max |mean| {np.abs(group['mean']).max():.2f} "
                 f"at {lags[np.abs(group['mean']).argmax()]} ms, corrected p = {pval.min():.4f}, "
                 f"significant spans: {spans(sig, pval)}")
# one y range for both panels
lim = 1.3 * max(max(np.abs(r['group']['mean']).max() + r['group']['sem'].max(), r['group']['peak'])
                for r in results.values())

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# two columns, and one column for the paper
for name, nrows, ncols, figsize, font in [('final_figure', 1, 2, (10, 4), 11),
                                         ('final_figure_column', 2, 1, (3.5, 5.2), 8)]:
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, layout='constrained')
    for ax, (key, res) in zip(axes, results.items()):
        group = res['group']
        ax.axhline(group['peak'], linewidth=1.5, **perm_style)
        ax.axhline(-group['peak'], linewidth=1.5, **perm_style)
        ax.axhline(0, color='0.6', lw=.8)
        ax.plot(lags, group['mean'], color=color, lw=1.8)
        ax.fill_between(lags, group['mean'] - group['sem'], group['mean'] + group['sem'], color=color, alpha=.25, lw=0)
        # significant sign-flip lags as a bar under the curve, covering their lags +/- half a lag step
        lo, hi = -lim, lim
        step = (hi - lo) * 0.04
        for run in np.split(res['sig'], np.where(np.diff(res['sig']) > 1)[0] + 1):
            if len(run):
                ax.plot([lags[run[0]] - 5, lags[run[-1]] + 5], [lo + step] * 2, color='k', lw=4, solid_capstyle='butt')
        ax.set_xlabel('Lag (s)', fontstyle='italic')
        ax.xaxis.set_major_formatter(sec_ticks)
        ax.tick_params(labelbottom=True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    for ax in axes if nrows > 1 else axes[:1]:
        ax.set_ylabel(r'Sequenceness ($\times 10^{-3}$)', fontstyle='italic')  # seq is scaled by 1e3 above
    if nrows > 1:
        axes[0].set_xlabel('')
    axes[0].set_xlim(0, 500)
    axes[0].set_ylim(-lim, lim)
    handles = [plt.Line2D([], [], color='k', lw=4, label='Sign-flip')] + null_handles(['perm'])
    axes[0].legend(handles=handles, frameon=False, loc='upper right', fontsize=9, handlelength=3)
    fig.savefig(out_dir / f'{name}.pdf', dpi=300, bbox_inches='tight', transparent=True)

# sweep map: training time in y, lag in x, sequenceness in colour, with the three tests of plot_train_time.py
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

sel = np.where(c.TRAIN_TIMES <= max_train_time)[0]
train_times = c.TRAIN_TIMES[sel] * 10  # ms
sweep = c.subject_means(load('tdlm_a10'))[:, sel, :, :n_lags]  # (n_subjects, n_train_times, n_structures, n_lags)
mat = sweep[:, :, 0].mean(0)  # row 0 of the structure axis is the real transition structure
# uncorrected: 95th percentile, per training time, of the max |group mean| over lags of the 28 relabellings, as in
# plot_train_time.py (with 28 relabellings in mirrored pairs it interpolates between the two largest distinct values, so
# it is lower than the paper's threshold, the max, used in panels A and B)
perm_maxes = np.abs(sweep[:, :, 1:].mean(0)).max(-1)  # (n_train_times, n_relabellings)
sig_perm = np.abs(mat) > np.quantile(perm_maxes, 0.95, axis=-1)[:, None]
# state-permutation cluster test (replay_common.stats.state_perm_seq_cluster_stats), as in plot_train_time.py: group-mean
# sequenceness across subjects per cell, cells thresholded on their own uncorrected relabelling p of |mean|
# (cluster_threshold='perm', the default; plot_train_time.py uses 'maxlag'), cluster mass = sum of the mean, max over the
# whole map; relabellings reproducing the real structure or its reverse are removed from the null, ties within a
# tolerance; with 28 relabellings (in mirrored pairs, tied) a cell must be among the most extreme of the 29 structures
# to enter a cluster, and the smallest cluster p is 1 / 29 = .034
perm_test = state_perm_seq_cluster_stats(sweep.transpose(0, 2, 1, 3), alpha, cluster_threshold='maxlag')
pval_perm = perm_test['p_cluster']
if perm_test['removed']:
    print(f"state_perm_seq_cluster_stats removed relabellings {perm_test['removed']} (real structure or its reverse)")
# cell edges, each cell centred on its training time and lag
lag_edges = np.append(lags - 5, lags[-1] + 5)
time_edges = np.append(train_times - 5, train_times[-1] + 5)

fig, ax = plt.subplots(figsize=(7.5, 2.5), layout='constrained')
im = ax.pcolormesh(lag_edges, time_edges, mat, cmap='RdBu_r', vmin=-clim, vmax=clim, shading='flat')
contour_mask(ax, pval_perm < alpha, lag_edges, time_edges, halo=False, colors='#7189FF', linewidths=1.5, zorder=10)
dot_mask(ax, sig_perm, lag_edges, time_edges, s=10, c='black', edgecolors='white', linewidths=0.4, zorder=15)
ax.set_xlabel('Lag (s)', fontstyle='italic')
ax.xaxis.set_major_formatter(sec_ticks)
ax.set_ylabel('Training time (ms)', fontstyle='italic')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
cb = fig.colorbar(im, ax=ax, ticks=[-0.02, 0, 0.02], pad=0.01)
cb.set_label('Sequenceness', rotation=270, va='bottom')  # read top to bottom, facing the colour bar
cb.outline.set_visible(False)
fig.savefig(out_dir / 'final_sweep_map.pdf', dpi=300, bbox_inches='tight', transparent=True)

# legend only, same marks as the sweep map, as its own small figure
handles = [Line2D([], [], color='black', marker='o', ms=4, mec='white', mew=0.4, ls='',
                  label='Above the 95th percentile of state permutations\n(peak over lags, per training time, uncorrected)'),
           Line2D([], [], color='#7189FF', lw=1.5, label=f'State-permutation cluster ($p$ < {alpha})')]
fig_leg = plt.figure(figsize=(4, 1), layout='tight')
fig_leg.legend(handles=handles, loc='center', fontsize=12, frameon=False)
fig_leg.savefig(out_dir / 'final_sweep_map_legend.pdf', bbox_inches='tight', transparent=True)

for mask, mass, p in perm_test['clusters']:
    if p < alpha:
        i, j = np.where(mask)
        lines.append(f"Sweep map, TDLM 10 Hz alpha control: state-permutation cluster p = {p:.4f} (sequenceness mass {mass:+.3f}), "
                     f"training {train_times[i].min()}-{train_times[i].max()} ms, lags {lags[j].min()}-{lags[j].max()} ms")
lines.append(f"Sweep map, TDLM 10 Hz alpha control: cells beyond the uncorrected 95th percentile (training ms, lag ms): "
             f"{[(int(train_times[i]), int(lags[j])) for i, j in zip(*np.where(sig_perm))]}")

text = '\n'.join(lines)
(out_dir / 'final_summary.txt').write_text(text + '\n')
print(text)
