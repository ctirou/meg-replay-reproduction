"""Fig. 2a (Buch): keypress decoding of the decoders selected by buch_replay.py: balanced accuracy of the
cross-validated confusion matrices (decoding-confusion, decoding-summary), and time-resolved accuracy around the
button press (decoding-time{suffix}.pdf), cached per subject in BUCH_DERIV/replay/<subject>/data.
"""
import numpy as np
import matplotlib.pyplot as plt

from imblearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

from buch_base import DECOD_TMAX, DECOD_TMIN, KEYS, SFREQ
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, build_pipeline, load_practice, score_balanced_accuracy,
                               train_order)
from replay_common.stats import contiguous_regions, decod_stats
from replay_common.utils import ensured

subjects = BUCH_SUBJS
suffix = '_zca'

data_dir = BUCH_DERIV / 'replay'
out_dir = ensured(data_dir / 'group')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'font.serif': 'Arial'})

color = "#5995ED"

# decoders selected by buch_replay.py
data = [np.load(data_dir / subject / 'data' / f'replay{suffix}.npz', allow_pickle=True) for subject in subjects
        if (data_dir / subject / 'data' / f'replay{suffix}.npz').exists()]
cms = np.array([d['cv_confusion'] / d['cv_confusion'].sum(1, keepdims=True) for d in data]) * 100 # (n_subjects, actual, predicted)
balanced_accuracy = np.array([np.diag(cm).mean() for cm in cms])
detection = np.array([float(d['detection_rate']) for d in data]) * 100
rank1 = np.array([float(d['rank1_rate']) for d in data]) * 100
chance = 100 / len(KEYS)

# mean cross-validated confusion matrix
mean_cm = cms.mean(0)
fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
im = ax.imshow(mean_cm, cmap='Blues', vmin=0, vmax=100)
for i in range(len(KEYS)):
    for j in range(len(KEYS)):
        ax.text(j, i, f'{mean_cm[i, j]:.0f}', ha='center', va='center', color='white' if mean_cm[i, j] > 50 else 'black', fontsize=10)
ax.set_xticks(range(len(KEYS)), labels=KEYS)
ax.set_yticks(range(len(KEYS)), labels=KEYS)
ax.set_xlabel('Predicted key', fontstyle='italic')
ax.set_ylabel('Actual key', fontstyle='italic')
fig.colorbar(im, ax=ax, label='% of keypresses')
fig.savefig(out_dir / f'decoding-confusion{suffix}.pdf', dpi=150, bbox_inches='tight', transparent=True)

# keypress accuracy and detection of the typed sequences, one dot per subject
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(3.5, 3), layout='constrained')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for i, values in enumerate([balanced_accuracy, detection, rank1]):
    ax.scatter(i + rng.uniform(-.1, .1, len(values)), values, s=14, color=color, alpha=.5, edgecolor='none')
    sem = values.std(ddof=1) / np.sqrt(len(values))
    ax.errorbar(i + .3, values.mean(), 1.96 * sem, fmt='o', color='C7', capsize=3, ms=5)
ax.axhline(chance, xmin=0, xmax=1 / 3, color='grey', linestyle='-', alpha=0.5)
ax.set_xticks(range(3), labels=['Keypress\naccuracy', 'Sequence\np < .05', 'Sequence\nrank 1'])
ax.set_ylabel('%', fontstyle='italic')
ax.set_ylim(0, 100)
fig.savefig(out_dir / f'decoding-summary{suffix}.pdf', dpi=150, bbox_inches='tight', transparent=True)

print(f"n = {len(data)} subjects")
print(f"Balanced accuracy {balanced_accuracy.mean():.1f}% (chance {chance:.0f}%, paper 65.6%), "
      f"practice sequence detection {detection.mean():.1f}%, rank 1 {rank1.mean():.1f}% (paper 6-20%)")

# time-resolved keypress accuracy: the selected decoder (without its keypress averaging) cross-validated at each sample
# of the wide practice epochs (DECOD_TMIN to DECOD_TMAX, saved by buch_cut_and_reorder.py), cached per subject
from joblib import Parallel, delayed
from sklearn.model_selection import cross_val_score

def time_resolved_scores(subject, jobs=-1):
    fname = data_dir / subject / 'data' / f'decoding-time{suffix}_{DECOD_TMIN:g}_{DECOD_TMAX:g}.npy'
    if fname.exists():
        return np.load(fname)
    X, y, _ = load_practice(BUCH_DERIV / 'preprocessed' / subject / f'practice-decoding{suffix}-epo.fif')
    params = {k: v for k, v in np.load(data_dir / subject / 'data' / f'replay{suffix}.npz', allow_pickle=True)['params'].item().items()
              if not k.startswith('feature')}
    order = train_order(len(y))
    Xs, ys = X[order], y[order]
    splits = list(StratifiedKFold(n_splits=5, shuffle=False).split(Xs[:, :, 0], ys))
    def score_at(t):
        pipeline = Pipeline(steps=build_pipeline().steps[1:]).set_params(**params)
        return cross_val_score(pipeline, Xs[:, :, t], ys, cv=splits, scoring=score_balanced_accuracy).mean()
    scores = np.array(Parallel(n_jobs=jobs)(delayed(score_at)(t) for t in range(X.shape[-1])))
    np.save(fname, scores)
    return scores

subjects_time = [subject for subject in subjects if (data_dir / subject / 'data' / f'replay{suffix}.npz').exists()]
scores = np.array([time_resolved_scores(subject) for subject in subjects_time]) * 100
mean = scores.mean(0)
sem = scores.std(0) / np.sqrt(scores.shape[0])
times = DECOD_TMIN + np.arange(scores.shape[-1]) / SFREQ
alpha = 0.01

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
ax.set_xlim(DECOD_TMIN, DECOD_TMAX)
ax.text(times[-1], chance + .7, '$Chance$', fontstyle='italic', ha='right', fontsize=10)
ax.set_ylim(10, 45)
ax.text(0, 20, 'Button\npress', fontstyle='italic', ha='center', va='top', fontsize=10, backgroundcolor='white')
fig.savefig(out_dir / f'decoding-time{suffix}.pdf', dpi=150, bbox_inches='tight', transparent=True)
