"""Keypress decoding and replay detection in pre-training, inter-practice and post-training rest (Buch et al. 2021).

Not TDLM: see buch_replay_utils.py for the method. Per subject:
  1. decoder: an RBF SVM on the keypresses of the correctly typed 41324, its hyper-parameters searched under three
     criteria (F1, balanced and weighted accuracy), each permutation tested, and the decoder with the highest detection
     rate of the typed sequences kept; theta comes from its cross-validated confusion matrix;
  2. detection: forward (41324), reverse (42314) and control (33433) sequences in each rest period, at the 16 replay
     durations of Figure 2B, with the authors' code rules (original): their merging rule and the first 20 s of
     pre-training rest dropped.

Saved in BUCH_DERIV / replay / subject / data / replay{suffix}.npz: rates (rest, target, duration), the per-rest rates of
the inter-practice rests at 50 ms (per_trial), and the decoder (params, theta, cv_confusion, cv_proba, ...), which
buch_play.py, buch_stats_dummy.py and buch_stats_circular.py refit.

    python buch_replay.py
"""
import os
import sys
import gc
import numpy as np
import os.path as op

from buch_base import KEYS, SEQ_LEN, SFREQ
from buch_replay_utils import (BUCH_DERIV, BUCH_SUBJS, REST_LABELS, TARGETS, TSCLS, detect_replay, fit_decoder,
                               load_practice, load_rest, per_trial_rates, train_decoder, tscl_to_ms)
from replay_common.utils import ensured

is_cluster = os.getenv("SLURM_ARRAY_TASK_ID") is not None

subjects = BUCH_SUBJS
verbose = True
overwrite = True

suffix = '_zca' # per-block ZCA-whitened data, '' for the unwhitened ones
grid = 'usable' # 'paper' for the full 420 configurations
n_perm = 1000 # label permutations per criterion
original = True # authors' code rules, False for the STAR Methods ones
jobs = -1

# test
subject = subjects[0]

def process_subject(subject, jobs, verbose):

    raw_dir = BUCH_DERIV / 'preprocessed' / subject
    out_dir = ensured(BUCH_DERIV / 'replay' / subject / 'data')

    if op.exists(out_dir / f'replay{suffix}.npz') and not overwrite:
        print(f"Replay for {subject}{suffix} already processed.")
        return

    # decoder trained on the keypresses of the correctly typed sequences
    X, y, _ = load_practice(raw_dir / f'practice{suffix}-epo.fif', verbose)
    print(f"{subject}: {X.shape[0]} keypresses in {len(y) // SEQ_LEN} correct sequences, {X.shape[1]} sensors")
    chosen, results = train_decoder(X, y, grid, n_perm, jobs)
    if chosen is None:
        print(f"{subject}: no decoder beat its permutation null, skipped.")
        return
    cm = chosen['cv_confusion'].astype(float)
    print(f"Cross-validated confusion matrix:\n{chosen['cv_confusion']}")
    print("Per-key accuracy: " + "  ".join(f"key{k}={a:.2f}" for k, a in zip(KEYS, np.diag(cm) / np.maximum(cm.sum(1), 1))))
    fitted = fit_decoder(chosen['params'], X, y)
    del X
    gc.collect()

    rates = np.zeros((len(REST_LABELS), len(TARGETS), len(TSCLS)))
    per_trial = dict()
    for i, label in enumerate(REST_LABELS):
        Xrest, bounds = load_rest(raw_dir, label, suffix, original, verbose)
        print(f"Processing {label} rest: {Xrest.shape[0] / SFREQ:.0f} s in {len(bounds)} segment(s)...")
        for k, tscl in enumerate(TSCLS):
            res = detect_replay(fitted, Xrest, bounds, tscl, chosen['theta'], original)
            rates[i, :, k] = [res[name]['rate'] for name in TARGETS]
            if label == 'inter' and tscl == 2:
                per_trial = per_trial_rates(res, bounds)
            print(f"  {tscl_to_ms(tscl):4.0f} ms: " + "  ".join(f"{name}={res[name]['rate']:.2f}/s" for name in TARGETS)
                  + f"   [{res['forward']['n_tested']} tested]")
        del Xrest
        gc.collect()

    np.savez(out_dir / f'replay{suffix}.npz', tscls=np.array(TSCLS), rates=rates, rest_labels=np.array(REST_LABELS),
             targets=np.array(list(TARGETS)), per_trial=np.array([per_trial[name] for name in TARGETS]),
             theta=chosen['theta'], cv_confusion=chosen['cv_confusion'], cv_proba=chosen['cv_proba'],
             decoder=chosen['name'], params=chosen['params'], score=chosen['score'], pvalue=chosen['pvalue'],
             detection_rate=chosen['detection_rate'], rank1_rate=chosen['rank1_rate'],
             scores={name: res['score'] for name, res in results.items()},
             pvalues={name: res['pvalue'] for name, res in results.items()}, grid=grid, original=original)

if is_cluster:
    # Check that SLURM_ARRAY_TASK_ID is available and use it to get the subject
    try:
        subject_num = int(os.getenv("SLURM_ARRAY_TASK_ID"))
        subject = subjects[subject_num]
        jobs = int(os.getenv("SLURM_CPUS_PER_TASK"))
        process_subject(subject, jobs, verbose)
    except (IndexError, ValueError) as e:
        print("Error: SLURM_ARRAY_TASK_ID is not set correctly or is out of bounds.")
        sys.exit(1)
else:
    jobs = -1
    for subject in subjects:
        process_subject(subject, jobs, verbose)
