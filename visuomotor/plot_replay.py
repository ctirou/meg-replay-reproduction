"""Fig. 2c (visuomotor): sequenceness of the pre-task, inter-practice and post-task rest (replay.py), with the three
null thresholds (state permutations, stats_dummy.py, stats_circular.py).
"""
import numpy as np
import pickle
import matplotlib.pyplot as plt

from config import BIDS, SESS, SUBJS
from replay_common.plotting import NULL_STYLES, null_handles, plot_null_lines
from replay_common.stats import ALPHA, cluster_signflip, load_null, null_thresh, signflip_maxt, signflip_thresholds, summarise
from replay_common.utils import ensured

subjects = SUBJS
sessions = SESS

session = sessions[0]
seq_train = False # True for the classifiers trained on sequence blocks (replay.py with seq_train = True)
out_data_type = 'replay' if not seq_train else 'replay_seq_trained'
data_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type)
out_dir = ensured(data_dir / 'group')
lags = np.arange(51) * 10

pre_color = "#81A684"
post_color = "#57886C"
inter_color = "#466060"

# rest_ses[period][session] = (sf, sb), each (n_subjects, n_perms, n_lags), row 0 of the perm axis being the real
# transition matrix; inter is the sequence breaks concatenated in time (cont-rest-seq, from replay.py)
fnames = {'pre': 'rest-pre-{session}.pkl', 'post': 'rest-post-{session}.pkl', 'inter': 'cont-rest-seq-{session}.pkl'}
rest_ses = {period: {} for period in fnames}
# for session in sessions:
for period, fname in fnames.items():
    fwds, bkws, failed = [], [], []
    for subject in subjects:
        if period != 'inter' and subject == 'sub-02' and session == '01':  # no resting data for sub-02 session 01
            continue
        try:
            with open(data_dir / subject / 'data' / fname.format(session=session), 'rb') as f:
                fwd, bkw = pickle.load(f)
        except FileNotFoundError:
            failed.append(subject)
            continue
        fwds.append(np.array(fwd))
        bkws.append(np.array(bkw))
    if failed:
        print(f"{period} S{int(session)}: missing {failed}")
    rest_ses[period][session] = (np.array(fwds), np.array(bkws))

n_perms = 10000
sec_ticks = plt.FuncFormatter(lambda x, _: f'{x / 1000:g}')  # lags are in ms, tick labels in s

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# pre-task rest, post-task rest and inter-practice sequence breaks, first session only for now, one panel per period
# the curve and clusters are coloured by period, the line style of a threshold gives its null
panel_periods = [('pre', pre_color), ('post', post_color), ('inter', inter_color)]  # order of the panels

results = dict()  # stats per period, for the figure below
for period, color in panel_periods:
    seq_f, seq_b = rest_ses[period][session]  # (n_subjects, n_perms, n_lags)
    sx = seq_f[:, 0] - seq_b[:, 0]  # row 0 is the real transition matrix
    times = np.arange(sx.shape[-1]) * 10
    maxt = signflip_maxt(sx, n_perms=n_perms)
    clusters, _, t_thresh = cluster_signflip(sx, n_perms=n_perms)
    stats_out = dict(maxt=maxt, clusters=clusters, t_thresh=t_thresh)
    # 95th percentile of the state permutations (rows 1:): max |group mean| over lags per permutation (lag 0 excluded)
    diff = seq_f - seq_b  # (n_subjects, n_perms, n_lags)
    perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:, 1:], axis=0)), axis=-1)
    thresh_95 = np.quantile(perm_maxes, 0.95)
    # 95th percentile of the dummy classifiers and circular shifts, same statistic
    # inter nulls are computed on the concatenated breaks, as the real curves
    null_fname = 'cont-rest-inter' if period == 'inter' else f'rest-{period}'
    nulls = {kind: load_null([data_dir / subject / "data" / f"{kind}-{null_fname}-{session}.pkl" for subject in subjects])
             for kind in ['dummy', 'shift']}
    null_threshs = {kind: null_thresh(*null) for kind, null in nulls.items() if null is not None}
    results[period] = dict(maxt=maxt, clusters=clusters, thresh_95=thresh_95, nulls=nulls)
    print(summarise({'fwd-bkw': stats_out}, f"{period}-S{int(session)}"))
    print(f"  95th: perm {thresh_95:.4f}, " + ", ".join(f"{kind} {t:.4f} (n = {len(nulls[kind][0])})" for kind, t in null_threshs.items()))
    print(signflip_thresholds(stats_out))

# ymin = -0.04 if not seq_train else -0.07
# ymax = 0.06 if not seq_train else 0.1
ymin = -0.05 if not seq_train else -0.035
ymax = 0.06 if not seq_train else 0.035

fig, axes = plt.subplots(1, len(panel_periods), figsize=(8, 3), sharex=True, sharey=True, layout='constrained')
for ax, (period, color) in zip(axes, panel_periods):
    res = results[period]
    ax.axhline(res['thresh_95'], linewidth=1, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
    ax.axhline(-res['thresh_95'], linewidth=1, **{k: v for k, v in NULL_STYLES['perm'].items() if k != 'label'})
    plot_null_lines(ax, res['nulls'], lw=1)
    ax.axhline(0, color='0.6', lw=.8)
    ax.plot(times, res['maxt']['mean'], color=color, lw=1.8)
    ax.fill_between(times, res['maxt']['mean'] - res['maxt']['se'], res['maxt']['mean'] + res['maxt']['se'],
                    color=color, alpha=.25, lw=0)
    # ax.set_title(period.capitalize())
    ax.set_xlabel('Lag (s)', fontstyle='italic')
    ax.xaxis.set_major_formatter(sec_ticks)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # ax.grid(True, which='major', alpha=0.4, zorder=0)
    # ax.minorticks_on()
    # ax.grid(True, which='minor', alpha=0.1, linestyle=':', zorder=0)
# axes[0].set_ylabel('Sequenceness', fontstyle='italic')
axes[0].set_ylim(ymin, ymax)
# significant clusters as a bar under the curve (after plotting, as y axis is shared)
lo, hi = axes[0].get_ylim()
step = (hi - lo) * 0.045
for ax, (period, color) in zip(axes, panel_periods):
    for cl in results[period]['clusters']:
        if cl['pvalue'] < ALPHA:
            ax.plot([times[cl['first']], times[cl['last']]], [lo + step, lo + step],
                    color=color, lw=4, solid_capstyle='butt')
# axes[0].set_ylim(lo - step * 1.5, hi)
# handles = [plt.Line2D([], [], color='0.4', lw=4, label='cluster p < .05')]
# handles += null_handles(['perm'] + [kind for kind in ['dummy', 'shift'] if any(res['nulls'][kind] is not None for res in results.values())], lw=1)
# axes[-1].legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
if seq_train:
    axes[0].set_ylabel('Sequenceness', fontstyle='italic')
else:
    axes[0].set_yticklabels([])
fig.savefig(out_dir / f'pre-post-inter-panels-{session}.pdf', dpi=150, bbox_inches='tight', transparent=True)