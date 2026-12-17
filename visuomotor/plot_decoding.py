"""Fig. 2a (visuomotor): decoding accuracy of the random-block trials, from the scores saved by replay.py.
"""
import numpy as np
import matplotlib.pyplot as plt

from config import BIDS, SESS, SUBJS
from replay_common.stats import contiguous_regions, decod_stats
from replay_common.utils import ensured

subjects = SUBJS
sessions = SESS
seq_train = False # True for the classifiers trained on sequence blocks (replay.py with seq_train = True)
out_data_type = 'replay' if not seq_train else 'replay_seq_trained'

data_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type)
out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / out_data_type / 'group')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

# first session only for now
session = sessions[0]

# load scores
scores = []
for subject in subjects:
    scores.append(np.load(data_dir / subject / "data" / f"mean_scores_{session}.npy"))
scores = np.array(scores) * 100
sem = scores.std(axis=0) / np.sqrt(scores.shape[0])
mean = scores.mean(axis=0)

times = np.linspace(-0.1, 0.6, scores.shape[-1])
chance = (1/5) * 100
alpha = 0.01

# color = "#004E98"
# color = "#3A6EA5"
color = "#5995ED"
ymin = 10
ymax = 55 if seq_train else 45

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
ax.set_ylim(ymin, ymax)
ax.text(0, ymax-5, '$Stimulus$', fontstyle='italic', ha='center', va='center', fontsize=10, backgroundcolor='white')
ax.text(0.57, 20.7, '$Chance$', fontstyle='italic', ha='right', fontsize=10)
fig.savefig(out_dir / f'decoding-{session}.pdf', dpi=150, bbox_inches='tight', transparent=True)