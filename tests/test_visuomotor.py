"""Equivalence of visuomotor/utils.py with the copies of its classifier helpers in the original scripts.

make_l1_pipeline, fit_label_pipeline, predict_rest and transition_matrix were defined in several scripts of slearn's
replay/tdlm/data_coum, in two versions each. visuomotor/utils.py keeps one version; the scripts that had the other one
now call it with what that version read from their globals (the call sites are checked in test_ports.py). These tests
check, on synthetic data, that both versions give the same outputs, bit for bit.

Usage, with the path of the original repository:
    ORIG_SLEARN_REPO=/path/to/slearn python -m pytest tests/test_visuomotor.py
"""
import ast
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SLEARN = Path(os.environ.get('ORIG_SLEARN_REPO', ''))
pytestmark = pytest.mark.skipif(not (SLEARN / 'base.py').exists(),
                                reason='set ORIG_SLEARN_REPO to the original repository')
COUM = SLEARN / 'replay' / 'tdlm' / 'data_coum'
SKLEARN = dict(np=np, LogisticRegression=LogisticRegression, make_pipeline=make_pipeline, StandardScaler=StandardScaler)
# the scripts with the versions that read the globals of the script (l1_lambda, best) or return every class
GLOBALS_VERSION = ('play.py', 'replay.py', 'stats_dummy.py')
SWEEPS = ('parameter_sweep/sweep.py', 'parameter_sweep/sweep_train_time.py', 'parameter_sweep/grid_search.py')


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_function(path, name, **namespace):
    """A function of an original script, without running the script: only its definition is executed, in a
    namespace holding the given globals (as the script's own globals)."""
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


@pytest.fixture(scope='module')
def vm():
    return load_module(ROOT / 'visuomotor' / 'utils.py', 'visuomotor_utils')


@pytest.fixture(scope='module')
def base():
    return load_module(SLEARN / 'base.py', 'orig_slearn_base')


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 30, 12)) + np.repeat(np.arange(1, 6), 16)[:, None, None] * 0.3 * rng.standard_normal(30)[None, :, None]
    y = np.repeat(np.arange(1, 6), 16)
    return dict(X=X, y=y, null=rng.standard_normal((40, 30)), rest=rng.standard_normal((30, 400)))


BESTS = [dict(l1_lambda=0.003, class_weight='balanced', scaler='standard'),
         dict(l1_lambda=0.001, class_weight=None, scaler='scalefunc'),
         dict(l1_lambda=0.0005, class_weight='balanced', scaler='scalefunc')]


def same_model(a, b, rest):
    return np.array_equal(a[-1].coef_, b[-1].coef_) and np.array_equal(a[-1].intercept_, b[-1].intercept_) \
        and np.array_equal(a.predict_proba(rest.T), b.predict_proba(rest.T))


def original_make_l1_pipeline(script):
    # every script set solver = 'liblinear'; the scripts of GLOBALS_VERSION also l1_lambda = 0.003, the default of theirs
    return load_function(COUM / script, 'make_l1_pipeline', solver='liblinear', l1_lambda=0.003, **SKLEARN)


@pytest.mark.parametrize('script', GLOBALS_VERSION + SWEEPS)
def test_make_l1_pipeline(vm, data, script):
    orig = original_make_l1_pipeline(script)
    X, y = data['X'][:, :, 5], data['y']
    calls = [((len(y), b['l1_lambda'], b['class_weight'], b['scaler']),) * 2 for b in BESTS]
    if script in GLOBALS_VERSION:  # make_l1_pipeline(n_train) -> make_l1_pipeline(n_train, l1_lambda)
        calls.append(((len(y),), (len(y), 0.003)))
    for old_args, new_args in calls:
        old, new = orig(*old_args), vm.make_l1_pipeline(*new_args)
        assert repr(old) == repr(new)
        assert same_model(old.fit(X, y == 1), new.fit(X, y == 1), data['rest'])


@pytest.mark.parametrize('script', ('replay.py', 'stats_dummy.py') + SWEEPS)
def test_fit_label_pipeline(vm, base, data, script):
    X, y, null, rest = data['X'], data['y'], data['null'], data['rest']
    for best in BESTS:
        orig = load_function(COUM / script, 'fit_label_pipeline', np=np, scale_samples=base.scale_samples, best=best,
                             make_l1_pipeline=original_make_l1_pipeline(script))
        for label in [1, 4]:
            if script in GLOBALS_VERSION:  # read the parameters from the global best of the script
                old = orig(X, y, null, 5, label)
            else:
                old = orig(X, y, null, 5, label, best['l1_lambda'], best['class_weight'], best['scaler'])
            new = vm.fit_label_pipeline(X, y, null, 5, label, best['l1_lambda'], best['class_weight'], best['scaler'])
            assert same_model(old, new, rest)


@pytest.mark.parametrize('script', ('replay.py', 'stats_dummy.py') + SWEEPS)
def test_predict_rest(vm, data, script):
    X, y, null, rest = data['X'], data['y'], data['null'], data['rest']
    pipelines = [vm.fit_label_pipeline(X, y, null, 5, label, 0.003, 'balanced') for label in range(1, 6)]
    bad = np.zeros(rest.shape[1], bool)
    bad[100:130] = True
    orig = load_function(COUM / script, 'predict_rest', np=np)
    if script in GLOBALS_VERSION:
        # replay.py: preds_array = predict_rest(...); preds_array = preds_array[:, :, 1] (now preds_array.T);
        # preds_array[:, bad] = np.nan; then preds_array.T to compute_1step_alpha. stats_dummy.py: the same in decode
        old = orig(pipelines, rest)[:, :, 1]
        new = vm.predict_rest(pipelines, rest).T
        old[:, bad], new[:, bad] = np.nan, np.nan
        assert old.shape == new.shape == (5, rest.shape[1])
        assert np.array_equal(old.T, new.T, equal_nan=True)
        assert np.array_equal(np.concatenate([old, old], axis=-1), np.concatenate([new, new], axis=-1), equal_nan=True)
    else:
        assert np.array_equal(orig(pipelines, rest), vm.predict_rest(pipelines, rest))


@pytest.mark.parametrize('script', GLOBALS_VERSION + SWEEPS)
def test_transition_matrix(vm, script):
    orig = load_function(COUM / script, 'transition_matrix', np=np)
    rng = np.random.default_rng(1)
    for seq in [rng.integers(0, 5, 300), np.array([0, 1, 2, 3, 4, 0, 1]), np.array([0, 0, 2, 2, 4]), rng.integers(0, 3, 50)]:
        for n_states in [None, 5]:
            assert np.array_equal(orig(seq, n_states=n_states), vm.transition_matrix(seq, n_states=n_states))


def test_scale_samples(vm, base):
    rng = np.random.default_rng(2)
    for X in [rng.standard_normal((30, 400)), rng.standard_normal((49, 30, 401)), np.zeros((0, 30))]:
        for scaler in ['standard', 'scalefunc']:
            assert np.array_equal(vm.scale_samples(X, dict(scaler=scaler)), base.scale_samples(X, dict(scaler=scaler)))
