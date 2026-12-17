"""Fig. 4: sequenceness of the play data and the rest for every value of the parameters of sweep.py.
"""
import sys
from pathlib import Path
import numpy as np
import pickle
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of visuomotor/
from config import BIDS, SESS, SUBJS
from params import grid
from replay_common.utils import ensured

subjects = SUBJS
sessions = SESS

session = sessions[0]
permute = True # also plot the 95th percentile of the state permutations, needs sweep.py to have been run with permute = True
show_thresh = True  # also draw the ±95th percentile lines (significance is shown as bars either way when permute)
zero_lw = 0.8  # line widths
curve_lw = 0.8
thresh_lw = 0.8
sig_lw = 3
sig_bottom, sig_step = 0.02, 0.035  # significance bar rows, in axes fraction: first row, spacing between values
data_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep')
out_dir = ensured(data_dir / 'group')

# sweeps[subject][param][value][period] = (sf, sb), each (n_perms, n_lags), row 0 of the perm
# axis being the real transition matrix; inter is the sequence breaks concatenated in time, play the reordered task data (from sweep.py)
sweeps, failed = dict(), []
for subject in subjects:
    try:
        with open(data_dir / subject / 'data' / f'sweep-{session}.pkl', 'rb') as f:
            sweeps[subject] = pickle.load(f)
    except FileNotFoundError:
        failed.append(subject)
if failed:
    print(f"S{int(session)}: missing {failed}")

def group_mean(param, value, period):
    ''' Mean fwd - bkw sequenceness across subjects for one value of a parameter and period, (n_lags,).'''
    sx = [res[param][value][period][0][0] - res[param][value][period][1][0] for res in sweeps.values()
          if period in res[param].get(value, {})]  # row 0 is the real transition matrix; sub-02 has no pre/post rest in session 01; value missing from older sweep files
    return np.mean(sx, axis=0), len(sx)

def group_perm_thresh(param, value, period):
    ''' 95th percentile of the state permutations (rows 1:): max |group mean| over lags per permutation (lag 0 excluded), as in plot_replay.py.'''
    diff = np.array([np.array(res[param][value][period][0]) - np.array(res[param][value][period][1]) for res in sweeps.values()
                     if period in res[param].get(value, {})])  # (n_subjects, n_perms, n_lags)
    assert diff.shape[1] > 1, "no permutations in the sweep files, run sweep.py with permute = True"
    perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:, 1:], axis=0)), axis=-1)
    return np.quantile(perm_maxes, 0.95)

sec_ticks = plt.FuncFormatter(lambda x, _: f'{x / 1000:g}')  # lags are in ms, tick labels in s

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

panel_periods = ['play', 'pre', 'post', 'inter']

# legend title, label of a value and colours of the values, per parameter, in plotting order
sweep_styles = {
    'l1_lambda': dict(title='Regularization strength', label=lambda v: f'{v:g}', cmap=plt.cm.plasma),
    'class_weight': dict(title='Class weight', label=lambda v: str(v), cmap=None),
    'train_time': dict(title='Training time', label=lambda v: f'{v} ms', cmap=plt.cm.viridis),
    'alpha': dict(title='Alpha control', label=lambda v: {None: 'none', 10: '10 Hz', 'custom': 'IAF-pre', 'period': 'IAF'}[v], cmap=None,
                  colors=["#C8553D", "#57886C", "#3E7CB1", "#E0A100"]),  # none, 10 samples (as in replay.py), pre-task IAF, IAF of each period
    'scaler': dict(title='Scaler', label=lambda v: {'standard': 'standard', 'scalefunc': '95th percentile'}[v], cmap=None),
}
legend_width = 0.12  # fraction of the figure width kept on the right for the legend, the same in every figure so the panels align
binary_colors = ["#57886C", "#C8553D"]  # parameters with two values: the one of replay.py first

# one figure per parameter, one panel per period, one curve (group mean) per value of the parameter
# the other parameters are at their best grid search values (center of sweep.py)
def value_colors(style, values):
    ''' Colours of the values of a parameter, in plotting order.'''
    if style.get('colors') is not None:
        return style['colors']
    if style['cmap'] is not None:
        return style['cmap'](np.linspace(0, 0.9, len(values)))
    return binary_colors

for param, style in sweep_styles.items():
    values = grid[param]
    colors = value_colors(style, values)
    fig, axes = plt.subplots(1, len(panel_periods), figsize=(11, 2.5), sharex=True, sharey=True, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1 - legend_width, 1))  # panels laid out in a fixed area, whatever the legend
    for ax, period in zip(axes, panel_periods):
        ax.axhline(0, color='0.6', lw=zero_lw)
        for i_val, (value, color) in enumerate(zip(values, colors)):
            mean, n = group_mean(param, value, period)
            if n == 0:  # value not in the sweep files yet
                if not any(value in res[param] for res in sweeps.values()):
                    print(f"{param} = {value}: in no sweep file, run sweep.py again")
                continue
            times = np.arange(mean.shape[-1]) * 10
            ax.plot(times, mean, color=color, lw=curve_lw)
            if permute:
                # threshold in the colour of its curve
                thresh_95 = group_perm_thresh(param, value, period)
                if show_thresh:
                    ax.axhline(thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
                    ax.axhline(-thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
                # lags where the group mean exceeds the threshold, with the sign of the mean (+ forward, - backward)
                with np.errstate(invalid='ignore'):  # lag 0 is nan
                    above = np.where(np.abs(mean) > thresh_95)[0]
                    sig = np.abs(mean) > thresh_95
                # significance bars in the colour of the curve, one row per value at the bottom of the panel (sign is read on the curve)
                # first value on the top row, as in the legend; y in axes fraction so the rows don't depend on the ylim
                # each significant lag covers its 10 ms bin (lag ± 5 ms): adjacent lags merge into one bar, an isolated lag is still visible
                if sig.any():
                    y = sig_bottom + (len(values) - 1 - i_val) * sig_step
                    ax.hlines(np.full(sig.sum(), y), times[sig] - 5, times[sig] + 5, color=color, lw=sig_lw,
                              transform=ax.get_xaxis_transform())
                if len(above):
                    above_str = ", ".join(f"{times[i]} ms ({mean[i]:+.4f})" for i in above)
                    print(f"{param} = {value}, {period}-S{int(session)}: perm 95th {thresh_95:.4f}, exceeded at {above_str}")
            # print(f"{param} = {value}, {period}-S{int(session)}: n = {n}, max |mean| {np.nanmax(np.abs(mean)):.4f} at {times[np.nanargmax(np.abs(mean))]} ms")
        # ax.set_title(period.capitalize())
        ax.set_xlabel('Lag (s)', fontstyle='italic')
        ax.xaxis.set_major_formatter(sec_ticks)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Sequenceness', fontstyle='italic')
    axes[0].set_ylim(-0.08, 0.05)
    handles = [plt.Line2D([], [], color=color, lw=curve_lw, label=style['label'](value)) for value, color in zip(values, colors)]
    if permute and param == next(iter(sweep_styles)):  # permutation legend on the first figure only
        if show_thresh:
            handles.append(plt.Line2D([], [], color='0.3', lw=thresh_lw, linestyle='-.', label='95% perm.'))
        handles.append(plt.Line2D([], [], color='0.3', lw=sig_lw, solid_capstyle='butt', label='> threshold'))
    leg = fig.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1 - legend_width, 0.5), fontsize=9)
    leg.set_in_layout(False)  # the legend doesn't resize the panels
    # no bbox_inches='tight': every figure keeps the same page size, so the panels align across figures
    # fig.savefig(out_dir / f'sweep-{param}-{session}.pdf', dpi=150, transparent=True)
    plt.close(fig)

# all parameters in one figure: one row per period, one column per parameter, no titles
# continuous parameters get a discrete colour strip under their column (first and last values), the others a legend
all_params = list(sweep_styles)  # columns, the scaler last
row_labels = {'play': 'Play', 'pre': 'Pre-task\nrest', 'post': 'Post-task\nrest', 'inter': 'Inter-block\nrest'}
fig, axes = plt.subplots(len(panel_periods), len(all_params), figsize=(13, 9), sharex=True, sharey=True, layout='constrained')
for j, param in enumerate(all_params):
    style = sweep_styles[param]
    values = grid[param]
    colors = value_colors(style, values)
    for i, period in enumerate(panel_periods):
        ax = axes[i, j]
        ax.axhline(0, color='0.6', lw=zero_lw)
        for i_val, (value, color) in enumerate(zip(values, colors)):
            mean, n = group_mean(param, value, period)
            if n == 0:  # value not in the sweep files yet
                continue
            times = np.arange(mean.shape[-1]) * 10
            ax.plot(times, mean, color=color, lw=curve_lw)
            if permute:
                thresh_95 = group_perm_thresh(param, value, period)
                if show_thresh:
                    ax.axhline(thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
                    ax.axhline(-thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
                with np.errstate(invalid='ignore'):  # lag 0 is nan
                    sig = np.abs(mean) > thresh_95
                if sig.any():  # same significance bars as in the per-parameter figures
                    y = sig_bottom + (len(values) - 1 - i_val) * sig_step
                    ax.hlines(np.full(sig.sum(), y), times[sig] - 5, times[sig] + 5, color=color, lw=sig_lw,
                              transform=ax.get_xaxis_transform())
        ax.xaxis.set_major_formatter(sec_ticks)
        # y axis on the right of every panel, tick labels and y label on the last column only
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.yaxis.tick_right()
        ax.tick_params(axis='y', labelright=j == len(all_params) - 1, labelleft=False)
        # if j == 0:
        #     ax.set_ylabel(row_labels[period])
        if j == len(all_params) - 1:
            ax.yaxis.set_label_position('right')
            ax.set_ylabel('Sequenceness', fontstyle='italic', rotation=270, labelpad=15)
    axes[-1, j].set_xlabel('Lag (s)', fontstyle='italic')
    # value key under the column
    if style['cmap'] is not None and style.get('colors') is None:
        cax = axes[-1, j].inset_axes([0.05, -0.5, 0.9, 0.07])
        n_val = len(values)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(n_val + 1), n_val), cmap=ListedColormap(colors)),
                          cax=cax, orientation='horizontal', ticks=[0.5, n_val - 0.5])
        cb.set_ticklabels([style['label'](values[0]), style['label'](values[-1])], fontsize=10)
        cb.ax.tick_params(length=0, which="both")
        cb.ax.minorticks_off()
        cb.outline.set_visible(False)
    else:
        handles = [plt.Line2D([], [], color=color, lw=curve_lw, label=style['label'](value)) for value, color in zip(values, colors)]
        axes[-1, j].legend(handles=handles, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=2,
                           fontsize=10, handlelength=1.5, columnspacing=1)
axes[0, 0].set_ylim(-0.1, 0.085)
# fig.supylabel('Sequenceness', fontstyle='italic')
# if permute:
#     perm_handles = [plt.Line2D([], [], color='0.3', lw=sig_lw, solid_capstyle='butt', label='> threshold')]
#     if show_thresh:
#         perm_handles.insert(0, plt.Line2D([], [], color='0.3', lw=thresh_lw, linestyle='-.', label='95% perm.'))
#     fig.legend(handles=perm_handles, frameon=False, loc='outside upper right', ncol=len(perm_handles), fontsize=10)
fig.savefig(out_dir / f'sweep-all-{session}.pdf', dpi=150, transparent=True)
plt.close(fig)
