"""Group decoding accuracy of the 8 stimuli over time, with cluster-corrected significance.

Reads {subject}_decoding_scores.npz of every participant in config.participants, saved by
02_classifier_training.py in the stats folder of the analysis: scores (n_times,), the accuracy averaged over the
cv folds, and times. Run from anywhere: python plots/decoding_plot_fig2.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of liu/
from config import load_params, participants
from replay_common.stats import contiguous_regions, decod_stats

P, data_dir, out_dir = load_params()
subjects = participants
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# load scores, (n_subjects, n_times), in %
scores = []
for subject in subjects:
    with np.load(data_dir / f"{subject}_decoding_scores.npz") as data:
        scores.append(data['scores'])
        times = data['times']
scores = np.array(scores) * 100
sem = scores.std(axis=0) / np.sqrt(scores.shape[0])
mean = scores.mean(axis=0)

chance = (1/8) * 100  # 8 stimuli
alpha = 0.01

color = "#5995ED"

fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.fill_between(times, mean - sem, mean + sem, alpha=0.2, color='C7')
ax.plot(times, mean, color='C7', alpha=1)
ax.axhline(chance, color='grey', linestyle='-', alpha=0.5)
ax.axvline(0, color='grey', lw=1)
pval = decod_stats(scores - chance, -1)
sig = pval < alpha
# highlight significant regions
for start, end in contiguous_regions(sig):
    ax.plot(times[start:end], mean[start:end], alpha=1, zorder=10, color=color)
ax.fill_between(times, mean - sem, mean + sem, where=sig, alpha=0.5, zorder=5, color=color)
ax.fill_between(times, mean - sem, chance, where=sig, alpha=0.3, zorder=5, facecolor=color)
ax.set_ylabel('Accuracy (%)', fontstyle='italic')
ax.set_xlabel('Time (s)', fontstyle='italic')
ax.set_ylim(10, 45)
# labels placed relative to the axes and the chance line, so they follow the data range
ax.text(0, 40, '$Stimulus$', fontstyle='italic', ha='center', va='center', fontsize=10, backgroundcolor='white')
ax.text(times[-1] - 0.03, chance + 0.7, '$Chance$', fontstyle='italic', ha='right', fontsize=10)
print(f"peak {mean.max():.1f}% at {times[mean.argmax()] * 1000:.0f} ms; significant (p < {alpha}): "
      + (", ".join(f"{times[start] * 1000:.0f}-{times[end - 1] * 1000:.0f} ms" for start, end in contiguous_regions(sig)) or "none"))
fig.savefig(out_dir / 'decoding.pdf', dpi=150, bbox_inches='tight', transparent=True)
