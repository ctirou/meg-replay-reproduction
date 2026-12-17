"""Group figures of the parameter sweep of sweep.py: one figure per parameter, one panel per period, one curve (group
mean of fwd - bkw sequenceness) per value of the parameter, the other parameters being those of params.reference.
Also one figure of all parameters, one row per period and one column per parameter (sweep-all.pdf).

python params_sweep/plot_sweep.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import load_params, participants
from params import grid, sweep_folder

# parameters and output folders of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params()

permute = True # also plot the 95th percentile of the state permutations, needs sweep.py to have been run with permute = True
show_thresh = True # also draw the 95th percentile lines; with permute, the lags above it are marked by bars either way
sig_bottom, sig_step = 0.014, 0.019 # rows of the significance bars, in axes fraction: first row, spacing between values
# line widths, in points, of the plots and of their legend entries
zero_lw = 0.8
curve_lw = 0.8
thresh_lw = 0.8
sig_lw = 3
data_dir = path_stats / sweep_folder()
out_dir = path_outputs / sweep_folder()
out_dir.mkdir(exist_ok=True)
lag_ms = 10 # duration of one lag (100 Hz)

# sweeps[participant][param][value][period] = (fwd, bkw), each (n_perms, n_lags), row 0 of the perm axis being the
# real transition matrix (from sweep.py)
sweeps, failed = dict(), []
for participant in participants:
    try:
        with open(data_dir / f'{participant}_sweep.pkl', 'rb') as f:
            sweeps[participant] = pickle.load(f)
    except FileNotFoundError:
        failed.append(participant)
if failed:
    print(f"missing {failed}")
if not sweeps:
    raise SystemExit(f"No <participant>_sweep.pkl in {data_dir}: run sweep.py first (liu/slurm/parameter_sweep.sbatch "
                     f"on a cluster)")

def group_mean(param, value, period):
    """Get the mean fwd - bkw sequenceness across participants for one value of a parameter and period, (n_lags,)."""
    sx = [res[param][value][period][0][0] - res[param][value][period][1][0] for res in sweeps.values()]
    return np.mean(sx, axis=0), len(sx)

def group_perm_thresh(param, value, period):
    """Get the 95th percentile of the state permutations (rows 1:) of the max |group mean| over lags, lag 0 excluded."""
    diff = np.array([np.array(res[param][value][period][0]) - np.array(res[param][value][period][1])
                     for res in sweeps.values()])  # (n_participants, n_perms, n_lags)
    assert diff.shape[1] > 1, "no permutations in the sweep files, run sweep.py with permute = True"
    perm_maxes = np.nanmax(np.abs(np.nanmean(diff[:, 1:, 1:], axis=0)), axis=-1)
    return np.quantile(perm_maxes, 0.95)

sec_ticks = plt.FuncFormatter(lambda x, _: f'{x / 1000:g}')  # lags are in ms, tick labels in s

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# periods of sweep.py, only those of the sweep files (no reordered localizer without run_reordered or sweep_reordered)
results_first = next(iter(sweeps.values())) # results[param][value][period] of one participant
periods_swept = next(iter(next(iter(results_first.values())).values()))
panel_periods = [period for period in ['concat', 'pre_rest', 'post_rest'] if period in periods_swept]

# legend title, label of a value and colors of the values, per parameter
sweep_styles = {
    'l1_lambda': dict(title='Regularization strength', label=lambda v: f'{v:g}', cmap=plt.cm.plasma),
    'class_weight': dict(title='Class weight', label=lambda v: str(v), cmap=None),
    'train_time': dict(title='Training time', label=lambda v: f'{v} ms', cmap=plt.cm.viridis),
    'alpha_corr': dict(title='Alpha correction', label=lambda v: 'yes' if v else 'no', cmap=None),
    'scaler': dict(title='Scaler', label=lambda v: {'standard': 'standard', 'scalefunc': '95th percentile'}[v],
                   cmap=None),
}
binary_colors = ["#57886C", "#C8553D"]  # parameters with two values, in the order of grid
# fraction of the figure width kept on the right for the legend, the same in every figure for the panels to align
legend_width = 0.12

def plot_values(ax, param, values, colors, period, report=False):
    """Plot the group mean of each value of param in period, with the 95th percentile of its state permutations and
    bars at the lags above it.

    Args:
        report: print the lags above the threshold
    """
    ax.axhline(0, color='0.6', lw=zero_lw)
    for i_value, (value, color) in enumerate(zip(values, colors)):
        mean, n = group_mean(param, value, period)
        times = np.arange(mean.shape[-1]) * lag_ms
        ax.plot(times, mean, color=color, lw=curve_lw)
        if not permute:
            continue
        # threshold in the color of its curve
        thresh_95 = group_perm_thresh(param, value, period)
        if show_thresh:
            ax.axhline(thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
            ax.axhline(-thresh_95, color=color, linestyle='-.', linewidth=thresh_lw)
        # lags where the group mean exceeds the threshold, with the sign of the mean (+ forward, - backward)
        with np.errstate(invalid='ignore'):  # lag 0 is nan
            sig = np.abs(mean) > thresh_95
        # one bar row per value at the bottom of the panel, the first value on top as in the legend; y in axes
        # fraction keeps the rows independent of the y limits
        if sig.any():
            y = sig_bottom + (len(values) - 1 - i_value) * sig_step
            ax.hlines(np.full(sig.sum(), y), times[sig] - 5, times[sig] + 5, color=color, lw=sig_lw,
                      transform=ax.get_xaxis_transform())
            if report:
                above_str = ", ".join(f"{times[i]} ms ({mean[i]:+.4f})" for i in np.flatnonzero(sig))
                print(f"{param} = {value}, {period}: perm 95th {thresh_95:.4f}, exceeded at {above_str}")


def perm_handles():
    """Get the legend entries of the permutation threshold lines and of the significance bars."""
    handles = [plt.Line2D([], [], color='0.3', lw=thresh_lw, linestyle='-.', label='Permutations')] if show_thresh else []
    return handles + [plt.Line2D([], [], color='0.3', lw=sig_lw, solid_capstyle='butt', label='> threshold')]


# values plotted and their colors, per parameter, for the figure of all parameters
values_plotted = dict()
for param, style in sweep_styles.items():
    # values of grid present in the sweep files, which can predate values added to grid since
    values = [value for value in grid[param] if all(value in res.get(param, {}) for res in sweeps.values())]
    missing_values = [value for value in grid[param] if value not in values]
    if missing_values:
        print(f"{param}: {missing_values} missing from the sweep files, not plotted")
    if not values:
        continue
    if style['cmap'] is not None:
        colors = style['cmap'](np.linspace(0, 0.9, len(values)))
    else:
        colors = binary_colors
    values_plotted[param] = values, colors
    fig, axes = plt.subplots(1, len(panel_periods), figsize=(11, 2.5), sharex=True, sharey=True, layout='constrained')
    fig.get_layout_engine().set(rect=(0, 0, 1 - legend_width, 1)) # panels in a fixed area, whatever the legend
    for ax, period in zip(axes, panel_periods):
        plot_values(ax, param, values, colors, period, report=True)
        ax.set_xlabel('Lag (s)', fontstyle='italic')
        ax.xaxis.set_major_formatter(sec_ticks)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Sequenceness', fontstyle='italic')
    axes[0].set_ylim(-0.045, 0.04)
    handles = [plt.Line2D([], [], color=color, lw=curve_lw, label=style['label'](value)) for value, color in zip(values, colors)]
    # the permutation entries go in the legend of the first figure only
    if permute and len(values_plotted) == 1:
        handles += perm_handles()
    legend = fig.legend(handles=handles, frameon=False, loc='center left', bbox_to_anchor=(1 - legend_width, 0.5),
                        fontsize=9)
    legend.set_in_layout(False) # the legend leaves the panels unchanged
    # same page size for every figure, for the panels to align across figures
    fig.savefig(out_dir / f'sweep-{param}.pdf', dpi=150, transparent=True)
    plt.close(fig)

plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# all parameters in one figure: one row per period, one column per parameter, the values of each parameter under its
# column, as a color strip of the first and last values for the parameters with a colormap, as a legend otherwise
row_labels = {'concat': 'Reordered\nlocalizer', 'pre_rest': 'Pre rest', 'post_rest': 'Post rest'}
n_cols = len(values_plotted)
fig, axes = plt.subplots(len(panel_periods), n_cols, figsize=(13, 9), sharex=True, sharey=True, layout='constrained')
for j, (param, (values, colors)) in enumerate(values_plotted.items()):
    style = sweep_styles[param]
    # axes[0, j].set_title(style['title'], fontsize=11)
    for i, period in enumerate(panel_periods):
        ax = axes[i, j]
        plot_values(ax, param, values, colors, period)
        ax.xaxis.set_major_formatter(sec_ticks)
        # y axis on the right of every panel, tick labels on the last column only
        ax.spines[['top', 'left']].set_visible(False)
        ax.yaxis.tick_right()
        ax.tick_params(axis='y', labelright=j == n_cols - 1, labelleft=False)
        # if j == 0:
        #     ax.set_ylabel(row_labels[period])
    axes[-1, j].set_xlabel('Lag (s)', fontstyle='italic')
    if style['cmap'] is not None:
        cax = axes[-1, j].inset_axes([0.05, -0.4, 0.9, 0.07])
        n_values = len(values)
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(n_values + 1), n_values),
                                                      cmap=ListedColormap(colors)),
                                cax=cax, orientation='horizontal', ticks=[0.5, n_values - 0.5])
        colorbar.set_ticklabels([style['label'](values[0]), style['label'](values[-1])], fontsize=9)
        colorbar.ax.tick_params(length=0, which='both')
        colorbar.ax.minorticks_off()
        colorbar.outline.set_visible(False)
    else:
        handles = [plt.Line2D([], [], color=color, lw=curve_lw, label=style['label'](value))
                   for value, color in zip(values, colors)]
        axes[-1, j].legend(handles=handles, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.3),
                           fontsize=8, handlelength=1.5)
for ax in axes[:, -1]:
    ax.yaxis.set_label_position('right')
    ax.set_ylabel('Sequenceness', fontstyle='italic', rotation=270, labelpad=15)
axes[0, 0].set_ylim(-0.065, 0.055)
# if permute:
#     fig.legend(handles=perm_handles(), frameon=False, loc='outside upper right', ncol=2, fontsize=9)
fig.savefig(out_dir / 'sweep-all.pdf', dpi=150, transparent=True)
plt.close(fig)
