"""Equivalence of replay_common with the original code it was taken from.

The functions of replay_common were copied from the original repositories, TDLM-repro_Liu-2019 (Liu dataset) and
slearn (replay/tdlm: visuomotor, Buch and Kurth-Nelson datasets, and base.py), and the few that existed in several
versions were merged. These tests check that nothing changed:
- functions copied verbatim have the same code (docstrings and comments aside) as every original copy;
- merged functions give exactly the same outputs (bit for bit) as each original version they replace.

Usage, with the paths of the original repositories (and of the Liu BIDS data for the ICA test):
    ORIG_LIU_REPO=/path/to/TDLM-repro_Liu-2019 ORIG_SLEARN_REPO=/path/to/slearn LIU_BIDS=/path/to/Liu/data \
        python -m pytest tests/test_replay_common.py
"""
import ast
import importlib.util
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_common import ica, osl, plotting, preprocessing, stats, tdlm, utils  # noqa: E402

LIU = Path(os.environ.get('ORIG_LIU_REPO', ''))
SLEARN = Path(os.environ.get('ORIG_SLEARN_REPO', ''))
pytestmark = pytest.mark.skipif(not (LIU / 'utils.py').exists() or not (SLEARN / 'base.py').exists(),
                                reason='set ORIG_LIU_REPO and ORIG_SLEARN_REPO to the original repositories')
COUM = SLEARN / 'replay' / 'tdlm' / 'data_coum'
KURTH = SLEARN / 'replay' / 'tdlm' / 'data_kurth'


def load_module(path, name):
    """Import an original module from its file, under a name that cannot clash with replay_common."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_function(path, name, **namespace):
    """Get a function defined in an original script without running the script: only its definition is executed,
    in a namespace holding the given globals."""
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def normalized_code(path, name, rename=None):
    """AST of a top-level function or assignment, without docstrings, renamed to `rename`."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
            [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
        if name in names:
            break
    else:
        raise KeyError(f'{name} not in {path}')
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    if rename is not None and isinstance(node, ast.FunctionDef):
        node.name = rename
    return ast.dump(node, include_attributes=False)


RC = Path(__file__).resolve().parents[1] / 'replay_common'
# replay_common object -> original copies it must be identical to: (file, name in that file)
VERBATIM = {
    ('osl', 'add_bads'): [('utils.py', 'add_bads'), ('osl_utils.py', 'add_bads')],
    ('osl', 'gesd'): [('utils.py', 'gesd'), ('osl_utils.py', 'gesd')],
    ('osl', 'annotate_bad_segments'): [('utils.py', 'annotate_bad_segments'), ('osl_utils.py', 'annotate_bad_segments')],
    ('osl', 'find_bad_channels'): [('utils.py', 'find_bad_channels'), ('osl_utils.py', 'find_bad_channels')],
    ('osl', 'detect_bads_matlab'): [('utils.py', 'detect_bads_matlab'), ('osl_utils.py', 'detect_bads_matlab')],
    ('ica', 'review_ica'): [('utils.py', 'review_ica')],
    ('preprocessing', 'artifact_to_zero'): [('utils.py', 'artifact_to_zero'), ('osl_utils.py', 'artifact_to_zero')],
    ('preprocessing', 'artifact_to_zero_epochs'): [('base.py', 'artifact_to_zero_epochs')],
    ('preprocessing', 'bad_mask'): [('utils.py', 'bad_mask'), ('osl_utils.py', 'bad_mask')],
    ('preprocessing', 'overlaps_bad'): [('utils.py', 'overlaps_bad'), ('osl_utils.py', 'overlaps_bad')],
    ('tdlm', '_shifted'): [('utils.py', '_shifted'), ('base.py', '_shifted')],
    ('tdlm', 'compute_1step_alpha'): [('utils.py', 'compute_1step_alpha'), ('base.py', 'compute_1step_alpha')],
    ('tdlm', 'circular_shift'): [('stats_circular.py', 'circular_shift')],
    ('stats', 'N_PERMS'): [('tdlm_stats.py', 'N_PERMS'), ('stats_utils.py', 'N_PERMS')],
    ('stats', 'ALPHA'): [('tdlm_stats.py', 'ALPHA'), ('stats_utils.py', 'ALPHA')],
    ('stats', '_t_per_lag'): [('tdlm_stats.py', '_t_per_lag'), ('stats_utils.py', '_t_per_lag')],
    ('stats', '_sign_flip_t'): [('tdlm_stats.py', '_sign_flip_t'), ('stats_utils.py', '_sign_flip_t')],
    ('stats', '_clusters'): [('tdlm_stats.py', '_clusters'), ('stats_utils.py', '_clusters')],
    ('stats', 'clusters'): [('tdlm_stats.py', 'clusters')],
    ('stats', 'signflip_maxt'): [('tdlm_stats.py', 'signflip_maxt'), ('stats_utils.py', 'signflip_maxt')],
    ('stats', 'cluster_signflip'): [('tdlm_stats.py', 'cluster_signflip'), ('stats_utils.py', 'cluster_signflip')],
    ('stats', 'summarise'): [('tdlm_stats.py', 'summarise'), ('stats_utils.py', 'summarise')],
    ('stats', 'signflip_thresholds'): [('stats_utils.py', 'signflip_thresholds')],
    ('stats', 'save_null'): [('04a_null_dummy_clf.py', 'save_raw'), ('04b_null_circular_shift.py', 'save_raw'),
                             ('stats_circular.py', 'save_raw'), ('stats_dummy.py', 'save_raw')],
    ('stats', 'load_null'): [('stats_utils.py', 'load_null')],
    ('stats', 'null_thresh'): [('tdlm_stats.py', 'null_thresh'), ('stats_utils.py', 'null_thresh')],
    ('stats', 'decod_stats'): [('tdlm_stats.py', 'decod_stats')],
    ('stats', 'contiguous_regions'): [('tdlm_stats.py', 'contiguous_regions')],
    ('stats', 'p_max_over_axis'): [('tdlm_stats.py', 'p_max_over_axis')],
    ('stats', 'state_perm_seq_cluster_stats'): [('tdlm_stats.py', 'state_perm_seq_cluster_stats'),
                                                ('base.py', 'state_perm_seq_cluster_stats')],
    ('plotting', 'NULL_STYLES'): [('tdlm_stats.py', 'NULL_STYLES'), ('stats_utils.py', 'NULL_STYLES')],
    ('plotting', 'plot_null_lines'): [('tdlm_stats.py', 'plot_null_lines'), ('stats_utils.py', 'plot_null_lines')],
    ('plotting', 'null_handles'): [('tdlm_stats.py', 'null_handles'), ('stats_utils.py', 'null_handles')],
    ('plotting', 'contour_mask'): [('plot_train_time_liu.py', 'contour_mask'), ('plot_train_time.py', 'contour_mask')],
    ('plotting', 'dot_mask'): [('plot_train_time_liu.py', 'dot_mask'), ('plot_train_time.py', 'dot_mask'),
                               ('final_figure.py', 'dot_mask')],
    ('utils', 'ensure_dir'): [('base.py', 'ensure_dir')],
    ('utils', 'ensured'): [('base.py', 'ensured')],
}


def original_path(fname):
    candidates = {'utils.py': LIU / 'utils.py', 'tdlm_stats.py': LIU / 'tdlm_stats.py',
                  '04a_null_dummy_clf.py': LIU / '04a_null_dummy_clf.py',
                  '04b_null_circular_shift.py': LIU / '04b_null_circular_shift.py',
                  'plot_train_time_liu.py': LIU / 'plots' / 'plot_train_time_liu.py',
                  'base.py': SLEARN / 'base.py', 'osl_utils.py': COUM / 'osl_utils.py',
                  'stats_utils.py': COUM / 'stats_utils.py', 'stats_circular.py': COUM / 'stats_circular.py',
                  'stats_dummy.py': COUM / 'stats_dummy.py',
                  'plot_train_time.py': COUM / 'parameter_sweep' / 'plot_train_time.py',
                  'final_figure.py': KURTH / 'final_figure.py'}
    return candidates[fname]


@pytest.mark.parametrize('module, name', list(VERBATIM))
def test_verbatim(module, name):
    new = normalized_code(RC / f'{module}.py', name)
    for fname, orig_name in VERBATIM[(module, name)]:
        assert normalized_code(original_path(fname), orig_name, rename=name) == new, f'{name} differs from {fname}'


# ----- merged functions: same outputs as every original version -----

@pytest.fixture(scope='module')
def originals():
    return dict(liu=load_module(LIU / 'utils.py', 'orig_liu_utils'),
                liu_stats=load_module(LIU / 'tdlm_stats.py', 'orig_liu_tdlm_stats'),
                base=load_module(SLEARN / 'base.py', 'orig_slearn_base'))


def test_scale_samples(originals):
    rng = np.random.default_rng(0)
    for X in [rng.standard_normal((40, 273)), rng.standard_normal((7, 3)), np.zeros((0, 273))]:
        for scaler in ['scalefunc', 'standard']:
            P = dict(scaler=scaler)
            assert np.array_equal(preprocessing.scale_samples(X, P, method='midpoint'),
                                  originals['liu'].scale_samples(X, P))
            assert np.array_equal(preprocessing.scale_samples(X, P, method='linear'),
                                  originals['base'].scale_samples(X, P))


def test_artifact_to_zero(originals):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20, 3000))
    X[rng.random(X.shape) < 0.001] *= 50  # outliers
    new = preprocessing.artifact_to_zero(X.copy())
    for orig in [originals['liu'].artifact_to_zero, originals['base'].artifact_to_zero]:
        old = orig(X.copy())
        assert np.array_equal(new[0], old[0]) and new[1] == old[1]
    X3 = X.reshape(4, 5, 3000)
    new, old = preprocessing.artifact_to_zero_epochs(X3), originals['base'].artifact_to_zero_epochs(X3)
    assert np.array_equal(new[0], old[0]) and new[1] == old[1]


def _raw_and_events(n_channels=5, sfreq=100., n_times=4000):
    import mne
    rng = np.random.default_rng(2)
    info = mne.create_info(n_channels, sfreq, 'mag')
    raw = mne.io.RawArray(rng.standard_normal((n_channels, n_times)), info, verbose='error')
    samples = np.arange(100, 3700, 90)
    codes = rng.permutation(np.tile(np.arange(1, 9), len(samples) // 8 + 1))[:len(samples)]
    random_events = np.c_[samples, np.zeros_like(samples), codes]
    seq_events = np.c_[np.arange(20), np.zeros(20, int), np.tile([1, 3, 7, 4, 8, 5, 2, 6], 3)[:20]]
    return raw, random_events, seq_events


def test_reorder(originals):
    import mne
    raw, random_events, seq_events = _raw_and_events()
    liu_reorder = load_function(LIU / '02b_reordering.py', 'reorder', np=np, mne=mne, verbose='error')
    base_reorder = originals['base'].reorder
    for dur, origs in [(0, [liu_reorder, base_reorder]), (50, [liu_reorder])]:
        new = preprocessing.reorder(random_events.copy(), seq_events, raw, dur=dur, nsamples=20)
        for orig in origs:
            old = orig(random_events.copy(), seq_events, raw, dur=dur, nsamples=20)
            assert np.array_equal(new[0].get_data(), old[0].get_data())
            assert np.array_equal(new[1], old[1]) and np.array_equal(new[2], old[2])


def test_circular_shift():
    liu_shift = load_function(LIU / '04b_null_circular_shift.py', 'circular_shift', np=np)
    probas = np.random.default_rng(3).random((500, 8))
    probas[[3, 4, 100, 250, 499]] = np.nan  # bad samples
    for seed in range(5):
        new = tdlm.circular_shift(probas, np.random.default_rng(seed))
        old = liu_shift(probas, np.random.default_rng(seed))
        assert np.array_equal(new, old, equal_nan=True)


def test_load_null(originals):
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as tmp:
        fnames = []
        for i, n_null in enumerate([10, 12, 11]):
            fnames.append(Path(tmp) / f'sub-{i}.pkl')
            stats.save_null(fnames[-1], [(rng.random(51), rng.random(51)) for _ in range(n_null)])
        fnames.append(Path(tmp) / 'missing.pkl')
        new, old = stats.load_null(fnames), originals['liu_stats'].load_null(fnames)
        assert all(np.array_equal(a, b) for a, b in zip(new, old))


def test_decod_stats_and_contiguous_regions(originals):
    X = np.random.default_rng(5).standard_normal((12, 70)) + np.r_[np.zeros(30), np.ones(20), np.zeros(20)]
    results = []
    for f in [stats.decod_stats, originals['liu_stats'].decod_stats, originals['base'].decod_stats]:
        np.random.seed(0)  # permutation_cluster_1samp_test draws from the global numpy RandomState
        results.append(f(X, 1))
    assert np.array_equal(results[0], results[1]) and np.array_equal(results[0], results[2])
    cond = results[0] < 0.05
    for c in [cond, ~cond, np.r_[True, cond[1:]]]:
        new = list(stats.contiguous_regions(c))
        assert new == list(originals['liu_stats'].contiguous_regions(c)) == list(originals['base'].contiguous_regions(c))


def test_contour_mask_kurth():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from scipy import ndimage
    kurth = load_function(KURTH / 'final_figure.py', 'contour_mask', np=np, LineCollection=LineCollection,
                          ndimage=ndimage)
    mask = np.random.default_rng(6).random((21, 50)) > 0.7
    x_edges, y_edges = np.arange(51) * 10 - 5, np.arange(22) * 10 + 95
    segments = []
    for f, kwargs in [(plotting.contour_mask, dict(halo=False)), (kurth, {})]:
        fig, ax = plt.subplots()
        f(ax, mask, x_edges, y_edges, inset=0.1, colors='purple', linewidths=1, **kwargs)
        segments.append([np.array(c.get_segments()) for c in ax.collections])
        plt.close(fig)
    assert len(segments[0]) == len(segments[1]) == 1 and np.array_equal(segments[0][0], segments[1][0])


# ----- ICA on real data (slow): both call patterns, Liu (filt_raw cleaned) and visuomotor (raw=) -----

LIU_BIDS = os.environ.get('LIU_BIDS', '')


@pytest.mark.skipif(not LIU_BIDS or not Path(LIU_BIDS).exists(), reason='set LIU_BIDS to the Liu BIDS data')
def test_apply_ica(originals):
    import mne
    fname = Path(LIU_BIDS) / 'sub-04' / 'meg' / 'sub-04_task-rst_run-01_meg.fif'
    raw = mne.io.read_raw_fif(fname, verbose='error').crop(0, 120).load_data(verbose='error')
    raw.resample(100, verbose='error')
    raw.filter(0.5, None, method='iir', iir_params=dict(order=1, ftype='butter'), verbose='error')
    raw_1hz = raw.copy().filter(1, None, verbose='error')
    eog = ('UADC003-2901',)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ['new_liu', 'old_liu', 'new_vm', 'old_vm']:
            (tmp / d).mkdir()  # the Liu pipeline creates path_ica before calling apply_ica
        # Liu: the ICA is fitted on and applied to filt_raw
        new, new_table = ica.apply_ica(raw, label=fname.name, path_ica=tmp / 'new_liu', eog_channels=eog)
        old, old_table = originals['liu'].apply_ica(raw, label=fname.name, path_ica=tmp / 'old_liu')
        assert np.array_equal(new.get_data(), old.get_data()) and new_table.equals(old_table)
        # manual mode, from the saved ICA and table
        new, _ = ica.apply_ica(raw, label=fname.name, ica_mode='manual', path_ica=tmp / 'new_liu', eog_channels=eog)
        old, _ = originals['liu'].apply_ica(raw, label=fname.name, ica_mode='manual', path_ica=tmp / 'old_liu')
        assert np.array_equal(new.get_data(), old.get_data())
        # visuomotor: fitted on the 1 Hz copy, applied to the 0.5 Hz raw
        new, new_table = ica.apply_ica(raw_1hz, label=fname.name, raw=raw, path_ica=tmp / 'new_vm', eog_channels=eog,
                                       plot_sources=False)
        old, old_table = originals['base'].apply_ica(raw_1hz, label=fname.name, raw=raw, path_ica=tmp / 'old_vm',
                                                     eog_channels=eog)
        assert np.array_equal(new.get_data(), old.get_data()) and new_table.equals(old_table)
        new, _ = ica.apply_ica(raw_1hz, label=fname.name, raw=raw, ica_mode='manual', path_ica=tmp / 'new_vm',
                               eog_channels=eog)
        old, _ = originals['base'].apply_ica(raw_1hz, label=fname.name, raw=raw, ica_mode='manual',
                                             path_ica=tmp / 'old_vm', eog_channels=eog)
        assert np.array_equal(new.get_data(), old.get_data())


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
