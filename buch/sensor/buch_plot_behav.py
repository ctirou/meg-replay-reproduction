"""Behaviour of the Buch et al. 2021 training run: correct sequence speed (seq/s) over the 36 practice trials.

Per subject and trial, the median of the instantaneous correct sequence speed within the 10-s practice trial
(trial_speed_summary, ported from the authors' corrSeqSpeed.m). Group mean +/- SEM across subjects, with the
exponential learning curve L(t) = C1 + C2 * (1 - exp(-lambda t)) fitted to the group mean and its early-learning cutoff.

    python buch_plot_behav.py
"""
import numpy as np
import matplotlib.pyplot as plt

from buch_base import fit_learning_curve, trial_speed_summary
from buch_replay_utils import BUCH_DERIV, BUCH_SUBJS, load_events
from replay_common.utils import ensured

subjects = BUCH_SUBJS
n_trials = 36
out_dir = ensured(BUCH_DERIV / 'behav')
color = "#08306B"

# --- load data ---
perf, found = [], []
for subject in subjects:
    try:
        events = load_events(subject)
    except FileNotFoundError:
        continue
    perf.append(trial_speed_summary(subject, events, n_trials=n_trials)[0])
    found.append(subject)
perf = np.array(perf)  # (n_subjects, n_trials)
print(f"n = {len(found)}, missing {sorted(set(subjects) - set(found))}")

trials = np.arange(1, n_trials + 1)
mean = np.nanmean(perf, 0)
sem = np.nanstd(perf, 0, ddof=1) / np.sqrt(np.isfinite(perf).sum(0))

# --- learning curve ---
params, cutoff = fit_learning_curve(mean)
if params is not None:
    c1, c2, lam = params
    t_fit = np.linspace(1, n_trials, 200)
    y_fit = c1 + c2 * (1 - np.exp(-lam * t_fit))
    print(f"L(t) = {c1:.3f} + {c2:.3f} * (1 - exp(-{lam:.3f} t)), early learning up to trial {cutoff}")

# --- plot ---
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# fig, ax = plt.subplots(figsize=(6, 4), layout='tight')
fig, ax = plt.subplots(1, 1, figsize=(9, 4), layout='tight')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# mean +/- SEM per trial, lighter after the cutoff
for sl, alpha in [(slice(0, cutoff), 0.6), (slice(cutoff, n_trials), 0.3)]:
    ax.errorbar(trials[sl], mean[sl], yerr=sem[sl], fmt='o', color=color, ecolor=color, elinewidth=1,
                markeredgecolor='none', alpha=alpha, zorder=5)
if params is not None:
    ax.plot(t_fit, y_fit, color='k', zorder=10, label='Learning curve fit')
ax.axvline(cutoff, color='grey', linestyle='--', lw=1, zorder=1)
# a tick at every trial, labelled only at the first, the cutoff and the last
ax.set_xticks(trials)
ax.set_xticklabels([str(t) if t in (1, cutoff, n_trials) else '' for t in trials])
ax.set_xlim(0.5, n_trials + 0.5)
ax.set_xlabel('Trial')
ax.set_ylabel('Correct sequence speed (seq/s)')
# ax.legend(frameon=False, loc='lower right')
ax.text(16, 0.45, "95% maximal\nperformance", color='k', ha='center', fontstyle='italic', backgroundcolor='white')

fig.savefig(out_dir / 'correct_sequence_speed.pdf', transparent=True)
plt.show()
