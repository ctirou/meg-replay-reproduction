''' Grid search over every combination of the parameters of params.grid except train_time, on the play data only.
The classifiers are all trained on one time point, TRAIN_TIME (ref['train_time'] of params.py by default: 'best', the
peak decoding time point of the subject between 0 and 200 ms, as in sweep.py; or a value in ms).

Two steps:
1. compute (default): for one subject and one chunk of the classifier combinations, the fwd - bkw sequenceness of the
   play data for every combination, real transition matrix and its state permutations, saved to
   parameter_sweep/<subject>/data/grid/grid-<session>-chunk<k>.npz. On the cluster, one SLURM array task per
   (subject, chunk): task = subject_index * N_CHUNKS + chunk (see slurm/grid_search.sbatch).
   Chunks already computed are skipped unless overwrite = True, so the job can be resubmitted to fill in missing ones.
2. collect: group mean across subjects and 95th percentile of the permutation null for each combination (as in
   plot_sweep.py), written to parameter_sweep/group/grid_search-<session>.csv:
       python grid_search.py collect

The table has one row per (combination, significant lag), and one row with empty lag_ms / sequenceness for the
combinations with no significant lag, so every tested combination is listed. Columns:
    l1_lambda, class_weight, scaler, alpha                           the parameters (alpha and class_weight as strings,
                                                                     None written as 'none')
    n_subjects       subjects in the group mean
    thresh_95        95th percentile of the max |group mean| over lags of the permutations
    n_sig            number of significant lags of the combination
    lag_ms           significant lag (ms), empty if none
    sequenceness     group mean fwd - bkw at that lag (+ forward, - backward), empty if none

Reading it back, e.g. the combination with the largest significant peak:
    df = pd.read_csv(path, dtype={'alpha': str, 'class_weight': str}, keep_default_na=False, na_values=[''])
    sig = df.dropna(subset=['lag_ms'])
    best = sig.loc[sig['sequenceness'].abs().idxmax()]
The group mean curves and thresholds of every combination are also saved in grid_search-<session>-curves.npz
(mean (n_combos, n_lags), thresh_95, lags_ms, params (n_combos, n_params) as strings, with columns param_keys).
'''
from pathlib import Path
import os
import sys
import gc
import itertools
import warnings
import os.path as op
import numpy as np
import pandas as pd
import mne
from joblib import Parallel, delayed
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import StratifiedKFold
from mne.decoding import SlidingEstimator, cross_val_multiscore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # config.py and utils.py of visuomotor/
from config import BIDS, SESS, SUBJS
from params import get_alpha_period, grid, ref
from replay_common.tdlm import compute_1step_alpha
from replay_common.utils import ensured
from utils import fit_label_pipeline, make_l1_pipeline, predict_rest, scale_samples, transition_matrix

subjects = SUBJS
sessions = SESS
session = sessions[0] # only session 01 for now
verbose = False
overwrite = True

random_state = 42
max_lag = 50
N_SHUF = 120 # all 5! orderings of the states: row 0 is the real one, the 119 others the permutation null
TRAIN_TIME = ref['train_time'] # training time point of every classifier: 'best' or ms after stimulus onset
N_CHUNKS = 12 # classifier combinations split in N_CHUNKS per subject, SLURM array of len(subjects) * N_CHUNKS tasks

data_type = 'preprocessed_for_tdlm'
data_dir = BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep'

# every combination: the classifier parameters, then alpha (the same classifier for every alpha)
CLF_KEYS = ['l1_lambda', 'class_weight', 'scaler']
PARAM_KEYS = CLF_KEYS + ['alpha']
CLF_COMBOS = list(itertools.product(*[grid[k] for k in CLF_KEYS]))
COMBOS = [dict(zip(CLF_KEYS, clf), alpha=alpha) for clf in CLF_COMBOS for alpha in grid['alpha']]
N_ALPHAS = len(grid['alpha'])

def chunk_fname(subject, chunk):
    return data_dir / subject / 'data' / 'grid' / f'grid-{session}-chunk{chunk:02d}.npz'

# same as sweep.py
def get_best_time(subject, X, y, times, jobs, verbose):
    ''' Peak decoding time point between 0 and 200 ms, as in replay.py (its scores are reused if they are there).'''
    scores_fname = BIDS / 'derivatives' / 'replay' / 'tdlm' / 'replay' / subject / 'data' / f'mean_scores_{session}.npy'
    if op.exists(scores_fname):
        mean_scores = np.load(scores_fname)
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        # C from the size of a training fold
        n_train = len(y) - len(y) // skf.get_n_splits()
        clf = SlidingEstimator(OneVsRestClassifier(make_l1_pipeline(n_train, ref['l1_lambda'])), n_jobs=jobs, verbose=verbose)
        scores = cross_val_multiscore(clf, X, y, cv=skf, verbose=verbose)
        mean_scores = np.mean(scores, axis=0)
    valid_times = np.where((times > 0) & (times <= 0.2))[0]
    return valid_times[np.argmax(mean_scores[valid_times])]

def process_chunk(subject, chunk, jobs):
    ''' fwd - bkw sequenceness of the play data for every combination of one chunk of the classifier combinations.'''
    fname = chunk_fname(subject, chunk)
    if op.exists(fname) and not overwrite:
        print(f"{subject} chunk {chunk}: already processed.")
        return
    ensured(fname.parent)
    clf_idx = np.array_split(np.arange(len(CLF_COMBOS)), N_CHUNKS)[chunk]

    # per-subject generator, same draws as sweep.py and replay.py
    rng = np.random.default_rng(seed=[random_state, int(subject[-2:])])

    raw_dir = BIDS / "derivatives" / "preprocessed" / data_type / "meg" / subject
    raws_og = mne.io.read_raw_fif(raw_dir / f"orig-{session}-raw.fif", preload=True, verbose=verbose)
    rdm_events_og = np.load(raw_dir / f"orig-rdm-{session}-events.npy", allow_pickle=False)

    picks = mne.pick_types(raws_og.info, meg=True, ref_meg=False, exclude='bads')
    epochs_og = mne.Epochs(raws_og, rdm_events_og, event_id=None, tmin=-0.1, tmax=0.6, baseline=None, preload=True, picks=picks, verbose=verbose)

    Xtrain = epochs_og.get_data()
    ytrain = epochs_og.events[:, 2] % 10
    times = epochs_og.times
    sfreq = epochs_og.info['sfreq']
    labels = [1, 2, 3, 4, 5]

    # the same training time point for every combination
    if TRAIN_TIME == 'best':
        train_idx = get_best_time(subject, Xtrain, ytrain, times, jobs, verbose)
    else:
        train_idx = np.argmin(np.abs(times - TRAIN_TIME / 1000))
    print(f"{subject}: training time {times[train_idx] * 1000:.0f} ms")

    # active null data, as in sweep.py
    active_null = epochs_og.copy().crop(tmax=0).get_data()
    rand_idx = rng.integers(0, active_null.shape[-1], size=active_null.shape[0])
    null_data = active_null[np.arange(active_null.shape[0]), :, rand_idx]

    del raws_og, epochs_og, active_null
    gc.collect()

    # play, the reordered task data as in play.py, with the transition matrix of its own sequence
    reordered_raw = mne.io.read_raw_fif(raw_dir / f"reordered-{session}-raw.fif", preload=True, verbose=verbose)
    reord_events = np.load(raw_dir / f"reordered-{session}-events.npy", allow_pickle=False)
    picks = mne.pick_types(reordered_raw.info, meg=True, ref_meg=False, exclude='bads')
    epochs_reord = mne.Epochs(reordered_raw, reord_events, event_id=None, tmin=-1, tmax=1, baseline=None, preload=True, picks=picks, verbose=verbose)
    play = reordered_raw.get_data(picks=picks)
    tf = transition_matrix((epochs_reord.events[:, 2] % 10) - 1, n_states=5)
    del reordered_raw, epochs_reord
    gc.collect()

    # alpha period in samples of every alpha value, for play ('custom' and 'period' are the same, see params.py)
    alpha_periods = [get_alpha_period(alpha, subject, session, 'play') for alpha in grid['alpha']]

    combo_idx, diffs = [], []
    for n, ci in enumerate(clf_idx):
        clf = dict(zip(CLF_KEYS, CLF_COMBOS[ci]))
        print(f"{subject} chunk {chunk}: {n + 1}/{len(clf_idx)} {clf}")
        label_pipelines = Parallel(n_jobs=min(jobs, len(labels)))(
            delayed(fit_label_pipeline)(Xtrain, ytrain, null_data, train_idx, label, clf['l1_lambda'], clf['class_weight'], clf['scaler'])
            for label in labels)
        preds = predict_rest(label_pipelines, scale_samples(play, clf))
        out = Parallel(n_jobs=min(jobs, N_ALPHAS))(
            delayed(compute_1step_alpha)(preds, tf, alpha_period=ap, max_lag=max_lag, rng=random_state, n_shuf=N_SHUF)
            for ap in alpha_periods)
        for a, (fwd, bkw) in enumerate(out):
            combo_idx.append(ci * N_ALPHAS + a)  # index in COMBOS
            diffs.append(fwd - bkw)
        del label_pipelines, preds, out
        gc.collect()

    # diff: (n_combos, n_perms, n_lags), row 0 of the perm axis the real transition matrix, lag 0 nan
    np.savez_compressed(fname, combo_idx=np.array(combo_idx), diff=np.array(diffs, dtype=np.float32), sfreq=sfreq,
                        train_time_ms=times[train_idx] * 1000)
    print(f"Saved {fname}")

def param_str(value):
    ''' Parameter value as written in the table, None as 'none'.'''
    return 'none' if value is None else value

def collect():
    ''' Group mean, permutation threshold and significant lags of every combination, from the chunk files.'''
    # only the subjects with every chunk, so that every combination has the same subjects
    complete = [s for s in subjects if all(op.exists(chunk_fname(s, c)) for c in range(N_CHUNKS))]
    missing = sorted(set(subjects) - set(complete))
    if missing:
        print(f"Incomplete or missing, left out: {missing}")
    assert complete, "no subject with every chunk, run the compute step first"

    rows = []
    means = np.full((len(COMBOS), max_lag + 1), np.nan)
    threshs = np.full(len(COMBOS), np.nan)
    for chunk in range(N_CHUNKS):
        files = [np.load(chunk_fname(s, chunk)) for s in complete]
        combo_idx = files[0]['combo_idx']
        assert all(np.array_equal(f['combo_idx'], combo_idx) for f in files), f"chunk {chunk}: different combinations across subjects, N_CHUNKS or the grid changed?"
        sfreq = float(files[0]['sfreq'])
        diff = np.stack([f['diff'] for f in files]).astype(float)  # (n_subjects, n_combos, n_perms, n_lags)
        lags_ms = np.arange(diff.shape[-1]) * 1000 / sfreq
        with warnings.catch_warnings():  # lag 0 is nan for every subject
            warnings.simplefilter('ignore', RuntimeWarning)
            group = np.nanmean(diff, axis=0)  # (n_combos, n_perms, n_lags)
        for k, ci in enumerate(combo_idx):
            mean = group[k, 0]
            # as in plot_sweep.py: max |group mean| over lags (lag 0 excluded) of every permutation, 95th percentile
            thresh = np.quantile(np.nanmax(np.abs(group[k, 1:, 1:]), axis=-1), 0.95)
            means[ci], threshs[ci] = mean, thresh
            with np.errstate(invalid='ignore'):  # lag 0 is nan
                sig = np.where(np.abs(mean) > thresh)[0]
            base_row = {key: param_str(COMBOS[ci][key]) for key in PARAM_KEYS}
            base_row.update(n_subjects=len(complete), thresh_95=thresh, n_sig=len(sig))
            if len(sig) == 0:
                rows.append({**base_row, 'lag_ms': np.nan, 'sequenceness': np.nan})
            for i in sig:
                rows.append({**base_row, 'lag_ms': lags_ms[i], 'sequenceness': mean[i]})
        del files, diff, group
        gc.collect()

    out_dir = ensured(data_dir / 'group')
    df = pd.DataFrame(rows, columns=PARAM_KEYS + ['n_subjects', 'thresh_95', 'n_sig', 'lag_ms', 'sequenceness'])
    df.to_csv(out_dir / f'grid_search-{session}.csv', index=False)
    np.savez(out_dir / f'grid_search-{session}-curves.npz', mean=means, thresh_95=threshs, lags_ms=lags_ms,
             params=np.array([[str(param_str(c[k])) for k in PARAM_KEYS] for c in COMBOS]), param_keys=np.array(PARAM_KEYS),
             subjects=np.array(complete))
    n_sig_combos = df.loc[df['n_sig'] > 0, PARAM_KEYS].drop_duplicates().shape[0]
    print(f"{len(COMBOS)} combinations, {n_sig_combos} with at least one significant lag, n = {len(complete)}")
    print(f"Saved {out_dir / f'grid_search-{session}.csv'}")

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'collect':
        collect()
    elif os.getenv("SLURM_ARRAY_TASK_ID") is not None:
        task = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        if task >= len(subjects) * N_CHUNKS:
            print(f"Error: SLURM_ARRAY_TASK_ID {task} out of bounds ({len(subjects) * N_CHUNKS} tasks).")
            sys.exit(1)
        subject, chunk = subjects[task // N_CHUNKS], task % N_CHUNKS
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK", 1))
        process_chunk(subject, chunk, jobs)
    else:
        jobs = 10
        for subject in subjects:
            for chunk in range(N_CHUNKS):
                process_chunk(subject, chunk, jobs)
        collect()

# python grid_search.py collect ## to run to get a group table, once all the chunks have been computed