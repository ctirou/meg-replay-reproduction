"""Training time sweep of the sequenceness: the classifiers are trained at every sample between train_tmin and
train_tmax, the other parameters being those of the analysis (PARAMS, see config.py).
Data, classifiers and TDLM are those of sweep.py, for the rest and the reordered localizer.
One <participant>_train_time.pkl per participant in <path_stats>/params_sweep, read by plots/plot_train_time.py, and
the rest probabilities of every training time in <participant>_probas_<pre_rest|post_rest>_train_time.npz.

Locally: python params_sweep/sweep_train_time.py (all participants, or those of TDLM_SUBJS)
Cluster: sbatch liu/slurm/train_time_sweep.sbatch (one SLURM array task per participant)
"""
import gc
import os
import os.path as op
import pickle
import sys

import numpy as np
from joblib import Parallel, delayed

# parameters, data loading, decoding and TDLM of sweep.py, which also puts liu/ on sys.path
from sweep import P, decode, load_folds, load_localizer, load_rest, path_stats, ref, sequenceness
from config import participants, reordered_transitions, rest_periods, rest_transitions, run_participants

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None
path_sweep = path_stats / 'params_sweep'
path_sweep.mkdir(exist_ok=True)

overwrite = True

# every sample of the localizer epochs between these two times (ms after stimulus onset) is a training time
train_tmin, train_tmax = 100, 300


def process_participant(participant, jobs):

    fname = path_sweep / f'{participant}_train_time.pkl'
    if op.exists(fname) and not overwrite:
        print(f"Training time sweep of {participant} already processed.")
        return

    # data of every period, cleaned with the parameters of the analysis, loaded once and reused for every training time
    *localizer, ch_names = load_localizer(participant)
    recordings = dict.fromkeys(recording for analyses in rest_periods.values() for recording in analyses.values())
    rests = {recording: load_rest(participant, recording, ch_names) for recording in recordings}
    folds = load_folds(participant, P)
    rest_tfs, tf = rest_transitions(participant), reordered_transitions(participant)
    print(f'{participant}: {len(folds)} folds of the reordered localizer')

    # half a sample of tolerance for the float times
    times = localizer[2]
    half_sample = (times[1] - times[0]) / 2
    train_secs = times[(times >= train_tmin / 1000 - half_sample) & (times <= train_tmax / 1000 + half_sample)]
    train_times = np.round(train_secs * 1000).astype(int)
    print(f'{participant}: training times (ms) {train_times}')

    all_probas = Parallel(n_jobs=jobs, verbose=10)(
        delayed(decode)(train_sec, ref['l1_lambda'], ref['class_weight'], ref['scaler'],
                        ref['solver'], P, localizer, rests, folds)
        for train_sec in train_secs)

    # rest probabilities of every training time, (n_train_times, n_times, n_states), the samples in bad segments
    # (bad, from the BAD_ annotations) handled as in 02_classifier_training.py
    for recording in ('pre_rest', 'post_rest'):
        np.savez(path_sweep / f'{participant}_probas_{recording}_train_time.npz',
                 probas=np.stack([probas[recording] for probas in all_probas]),
                 bad=rests[recording][1], train_times=train_times)

    del localizer, rests, folds
    gc.collect()

    # seq[period] = (fwd, bkw), each (n_train_times, n_perms, n_lags), row 0 of the perm axis being the real
    # transition matrix
    curves = [sequenceness(probas, ref, rest_tfs, tf) for probas in all_probas]
    seq = {period: tuple(np.array([np.asarray(curve[period][i]) for curve in curves]) for i in range(2))
           for period in curves[0]}

    with open(fname, 'wb') as f:
        pickle.dump(dict(train_times=train_times, seq=seq), f)


if __name__ == '__main__':
    if is_cluster:
        # the SLURM array index is a position in participants (config.py)
        try:
            participant = participants[int(os.getenv("SLURM_ARRAY_TASK_ID"))]
            jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        except (IndexError, ValueError, TypeError):
            print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
            sys.exit(1)
        # outside the try: errors raised during the analysis are not reported as a bad task ID
        process_participant(participant, jobs)
    else:
        for participant in run_participants:
            process_participant(participant, -1)
