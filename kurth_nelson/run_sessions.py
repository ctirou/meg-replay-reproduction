"""Per session: train the classifiers, decode the planning periods, compute sequenceness.

    python run_sessions.py [n_jobs]

Writes output/session{N}.npz with, per planning trial (fwd - bwd, true + 28 relabelled structures, 60 lags):
    corr_l1   correlation sequenceness, classifiers at sample 21 for the 10 L1 values (Fig 3B)
    corr_tt   correlation sequenceness, L1 = 0.006, classifiers at each training time 100 ... 400 ms
    tdlm_a0   TDLM without alpha control, same classifiers as corr_tt
    tdlm_a10  TDLM with 10 Hz alpha control, same classifiers as corr_tt
and acc, the cross-validated accuracy at each training time.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys
import time

import numpy as np
from joblib import Parallel, delayed

import common as c


def run(ses):
    n = ses['session']
    out = c.OUT / f'session{n}.npz'
    if out.exists():
        return f'session {n}: done already'
    t0 = time.time()
    beh = c.behavior(n)
    X, pic, null_idx, states = c.localizer(ses, beh)
    raw_null = X[:, null_idx].T
    null = raw_null / c.prctile95(raw_null)

    models = []
    for lam in c.L1:
        data = X[:, pic + c.TRAIN_SAMPLE].T
        models.append(c.train(data / c.prctile95(data), null, states, lam))

    folds = c.cv_folds(states, np.random.default_rng(2000 + n))
    acc = []
    for o in c.TRAIN_TIMES:
        data = X[:, pic + o].T
        pred = np.zeros(len(states), int)
        for tr, te in folds:
            s = c.prctile95(data[tr])
            betas, icpt = c.train(data[tr] / s, raw_null[tr] / c.prctile95(raw_null[tr]), states[tr], c.L1_FIXED)
            pred[te] = (data[te] / s @ betas.T + icpt).argmax(1) + 1
        acc.append((pred == states).mean())
        models.append(c.train(data / c.prctile95(data), null, states, c.L1_FIXED))
    del X

    betas = np.array([m[0] for m in models])
    icpt = np.array([m[1] for m in models])
    structures, tfs = c.transitions(), c.transition_matrices()
    n_l1 = len(c.L1)
    res = {k: [] for k in ('corr_l1', 'corr_tt', 'tdlm_a0', 'tdlm_a10')}
    for d in c.planning_trials(ses, beh):
        p = c.predict(d, betas, icpt)
        corr = [c.correlation_sequenceness(p[:, :, i], structures) for i in range(p.shape[2])]
        res['corr_l1'].append(corr[:n_l1])
        res['corr_tt'].append(corr[n_l1:])
        res['tdlm_a0'].append([c.tdlm(p[:, :, i], 0, tfs) for i in range(n_l1, p.shape[2])])
        res['tdlm_a10'].append([c.tdlm(p[:, :, i], c.ALPHA_PERIOD, tfs) for i in range(n_l1, p.shape[2])])
    np.savez(out, acc=np.array(acc), **{k: np.array(v, np.float32) for k, v in res.items()})
    return f'session {n}: {len(res["corr_l1"])} planning trials, {time.time() - t0:.0f} s'


if __name__ == '__main__':
    c.OUT.mkdir(exist_ok=True)
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for msg in Parallel(n_jobs=n_jobs, return_as='generator_unordered')(delayed(run)(s) for s in c.sessions()):
        print(msg, flush=True)
