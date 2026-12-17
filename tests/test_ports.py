"""The scripts of each dataset are the original scripts, statement for statement.

Apart from their imports (the shared functions now come from replay_common, tested in test_replay_common.py), the
scripts must be identical to the original ones: same statements, same function definitions, same constants. The only
differences allowed are listed here, one by one: functions moved to replay_common, and the documented changes
(participants, variants, paths, ICA mode, names of output files).

Usage, with the paths of the original repositories:
    ORIG_LIU_REPO=/path/to/TDLM-repro_Liu-2019 ORIG_SLEARN_REPO=/path/to/slearn python -m pytest tests/test_ports.py
"""
import ast
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIU = Path(os.environ.get('ORIG_LIU_REPO', ''))
SLEARN = Path(os.environ.get('ORIG_SLEARN_REPO', ''))
pytestmark = pytest.mark.skipif(not (LIU / 'utils.py').exists() or not (SLEARN / 'base.py').exists(),
                                reason='set ORIG_LIU_REPO and ORIG_SLEARN_REPO to the original repositories')
KURTH = SLEARN / 'replay' / 'tdlm' / 'data_kurth'
COUM = SLEARN / 'replay' / 'tdlm' / 'data_coum'


class Normalize(ast.NodeTransformer):
    """Renames identifiers and string constants, and drops keyword arguments, before comparing two codes."""

    def __init__(self, rename=None, drop_keywords=()):
        self.rename, self.drop_keywords = rename or {}, set(drop_keywords)

    def visit_Name(self, node):
        node.id = self.rename.get(node.id, node.id)
        return node

    def visit_FunctionDef(self, node):
        node.name = self.rename.get(node.name, node.name)
        self.generic_visit(node)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = self.rename.get(node.value, node.value)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        node.keywords = [k for k in node.keywords if k.arg not in self.drop_keywords]
        return node


class StripDocstrings(ast.NodeTransformer):
    """Removes the docstrings of the functions."""

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and \
                isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
        return node


def is_syspath_insert(node):
    """sys.path.insert(...), which puts the folder of config.py and utils.py on sys.path for an import."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and \
        ast.unparse(node.value.func) == 'sys.path.insert'


def statements(path, drop=(), rename=None, drop_keywords=(), transform=None, skip_syspath=False):
    """Top-level statements of a script, without imports, module docstring and the functions/assignments in drop.
    transform: an ast.NodeTransformer applied first; skip_syspath: also without the sys.path.insert lines."""
    tree = ast.parse(Path(path).read_text())
    if transform is not None:
        tree = transform.visit(tree)
    tree = Normalize(rename, drop_keywords).visit(tree)
    out = []
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (skip_syspath and is_syspath_insert(node)):
            continue
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # module docstring
        names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
            [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
        if set(names) & set(drop):
            continue
        out.append(ast.dump(node, include_attributes=False))
    return out


def assigned_value(path, name):
    """Value of a top-level assignment made of literals and dict() calls (e.g. a list, or a dict of dicts)."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return eval(compile(ast.Expression(node.value), str(path), 'eval'), {'__builtins__': {}}, {'dict': dict})
    raise KeyError(name)


# (new script, original script, functions/assignments removed or changed, renames in the new script)
LIU_SCRIPTS = [
    ('01_preprocessing.py', '01_preprocessing.py', ('ica_mode',), None),
    ('02_classifier_training.py', '02_classifier_training.py', (), None),
    ('02b_reordering.py', '02b_reordering.py', ('reorder',), None),
    ('03_replay.py', '03_replay.py', (), None),
    ('04a_null_dummy_clf.py', '04a_null_dummy_clf.py', ('save_raw',), {'save_null': 'save_raw'}),
    ('04b_null_circular_shift.py', '04b_null_circular_shift.py', ('circular_shift', 'save_raw'), {'save_null': 'save_raw'}),
    ('config.py', 'config.py', ('participants', 'VARIANTS', 'variant'), None),
    ('params_sweep/params.py', 'params_sweep/params.py', (), None),
    ('params_sweep/sweep.py', 'params_sweep/sweep.py', (), None),
    ('params_sweep/sweep_train_time.py', 'params_sweep/sweep_train_time.py', (), None),
    ('params_sweep/plot_sweep_final.py', 'params_sweep/plot_sweep_final.py', (), None),
    ('plots/decoding_plot_fig2.py', 'plots/decoding_plot_fig1.py', (), None),  # Fig. 2 of the paper
    ('plots/reordered_plot_fig2.py', 'plots/reordered_plot_fig1.py', (), None),
    ('plots/replay_plot_fig2.py', 'plots/replay_plot_fig1.py', (), None),
    ('plots/plot_train_time_liu.py', 'plots/plot_train_time_liu.py', ('contour_mask', 'dot_mask'), None),
]


# messages that named files of the original repository not included here (sync_data.sh, which copied the files to and
# from the cluster): {new script: {new text: original text}}
LIU_MESSAGES = {
    'params_sweep/plot_sweep_final.py': {
        ': run sweep.py first (liu/slurm/parameter_sweep.sbatch on a cluster)':
            ": run sweep.py (or 'sync_data.sh out sweep' once the cluster jobs are done) first"},
}


class Messages(ast.NodeTransformer):
    """Puts back the original text of the messages of LIU_MESSAGES (each must be found once)."""
    def __init__(self, texts):
        self.texts, self.found = texts, []

    def visit_Constant(self, node):
        if node.value in self.texts:
            self.found.append(node.value)
            node.value = self.texts[node.value]
        return node


@pytest.mark.parametrize('new, orig, drop, rename', LIU_SCRIPTS)
def test_liu_script(new, orig, drop, rename):
    messages = Messages(LIU_MESSAGES.get(new, {}))
    assert statements(ROOT / 'liu' / new, drop, rename, transform=messages) == statements(LIU / orig, drop)
    assert sorted(messages.found) == sorted(LIU_MESSAGES.get(new, {}))


def test_liu_documented_changes():
    # sub-01 is analysed (n = 22); the GitHub list had it commented out (n = 21)
    assert assigned_value(ROOT / 'liu' / 'config.py', 'participants') == \
        ['sub-01'] + assigned_value(LIU / 'config.py', 'participants')
    # only the variant of the figures is kept, unchanged; 'final' (PARAMS) is unchanged
    orig_variants = assigned_value(LIU / 'config.py', 'VARIANTS')
    assert assigned_value(ROOT / 'liu' / 'config.py', 'VARIANTS') == {'final_figure2': orig_variants['final_figure2']}
    # every Liu figure (Figs. 2, 3 and 6b) uses 'final_figure2', now the default variant ('final' in the original), in
    # config.py and in the SLURM launchers
    assert "variant = os.getenv('TDLM_VARIANT', 'final')\n" in (LIU / 'config.py').read_text()
    assert "variant = os.getenv('TDLM_VARIANT', 'final_figure2')\n" in (ROOT / 'liu' / 'config.py').read_text()
    launchers = sorted((ROOT / 'liu' / 'slurm').glob('*.sbatch'))
    assert len(launchers) == 4
    for f in launchers:
        assert 'export TDLM_VARIANT=${TDLM_VARIANT:-final_figure2}\n' in f.read_text(), f.name
    # ICA: the components saved in path_ica are applied without the interactive review ('manual' instead of 'review')
    src = (ROOT / 'liu' / '01_preprocessing.py').read_text()
    assert "ica_mode = os.getenv('TDLM_ICA_MODE', 'manual')" in src


def test_liu_utils():
    """liu/utils.py: the functions of the original utils.py not moved to replay_common, unchanged, and scale_samples
    bound to the midpoint percentile (its equivalence is tested in test_replay_common.py)."""
    new_defs = statements(ROOT / 'liu' / 'utils.py', drop=('scale_samples',))
    orig = ast.parse((LIU / 'utils.py').read_text())
    moved = {'add_bads', 'gesd', 'annotate_bad_segments', 'find_bad_channels', 'detect_bads_matlab', 'review_ica',
             'apply_ica', 'artifact_to_zero', 'scale_samples', 'bad_mask', 'overlaps_bad', '_shifted',
             'compute_1step_alpha'}
    kept = [n.name for n in orig.body if isinstance(n, ast.FunctionDef) and n.name not in moved]
    assert new_defs == statements(LIU / 'utils.py', drop=moved)
    assert len(new_defs) == len(kept)


def test_kurth_nelson():
    # common.py: the local version, identical to slearn's except for the paths (DATA, RAW, OUT)
    assert statements(ROOT / 'kurth_nelson' / 'common.py', ('HERE', 'DATA', 'RAW', 'OUT')) == \
        statements(KURTH / 'common.py', ('HERE', 'DATA', 'RAW', 'OUT'))
    assert statements(ROOT / 'kurth_nelson' / 'run_sessions.py') == statements(KURTH / 'run_sessions.py')
    # final_figure.py: contour_mask and dot_mask from replay_common (contour_mask without the white halo, as the
    # original), and the sweep map saved as final_sweep_map.pdf instead of final_sweep_map2.pdf
    new = statements(ROOT / 'kurth_nelson' / 'final_figure.py', drop_keywords=('halo',),
                     rename={'final_sweep_map.pdf': 'final_sweep_map2.pdf'})
    assert new == statements(KURTH / 'final_figure.py', ('contour_mask', 'dot_mask'))


# ---------------------------------------------------------------- visuomotor (slearn replay/tdlm/data_coum)

class VisuomotorCallSites(ast.NodeTransformer):
    """The call sites of the helpers merged in visuomotor/utils.py, changed in the original code as in the new one
    (the equivalence of the two versions of each helper is tested in test_visuomotor.py):
    make_l1_pipeline(n_train) -> make_l1_pipeline(n_train, l1_lambda), l1_lambda having been the default of the copy
        of play.py, replay.py and stats_dummy.py (their global l1_lambda)
    fit_label_pipeline(X, y, null_data, best_time, label) -> (..., best['l1_lambda'], best['class_weight'],
        best['scaler']), which the copy of replay.py and stats_dummy.py read from their global best
    predict_rest(...)[:, :, 1] -> predict_rest(...).T, and in replay.py preds_array[:, :, 1] -> preds_array.T (its
        preds_array always comes from predict_rest): predict_rest now returns the probabilities of the positive class,
        (n_times, n_labels), instead of every class, (n_labels, n_times, 2)"""

    def __init__(self, transpose_preds_array=False):
        self.transpose_preds_array = transpose_preds_array

    def visit_Call(self, node):
        self.generic_visit(node)
        name = getattr(node.func, 'id', None)
        if name == 'make_l1_pipeline' and len(node.args) == 1 and not node.keywords:
            node.args.append(ast.Name('l1_lambda', ast.Load()))
        elif name == 'fit_label_pipeline' and len(node.args) == 5 and not node.keywords:
            node.args += [ast.parse(f"best['{k}']", mode='eval').body for k in ('l1_lambda', 'class_weight', 'scaler')]
        return node

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if ast.unparse(node.slice) == '(:, :, 1)':
            target = node.value
            if (isinstance(target, ast.Call) and getattr(target.func, 'id', None) == 'predict_rest') or \
                    (self.transpose_preds_array and isinstance(target, ast.Name) and target.id == 'preds_array'):
                return ast.Attribute(target, 'T', ast.Load())
        return node


CLASSIFIER_HELPERS = ('make_l1_pipeline', 'fit_label_pipeline', 'predict_rest', 'transition_matrix')
# (script, functions moved to visuomotor/utils.py or replay_common, assignments removed): every script set
# solver = 'liblinear', the solver of make_l1_pipeline, now in visuomotor/utils.py
VM_SCRIPTS = [
    ('preproc_rest.py', (), ()),
    ('cut_and_reorder.py', (), ()),
    ('get_iaf.py', (), ()),
    ('play.py', ('make_l1_pipeline', 'transition_matrix'), ('solver',)),
    ('replay.py', CLASSIFIER_HELPERS, ('solver',)),
    ('stats_dummy.py', CLASSIFIER_HELPERS + ('save_raw', 'n_breaks_used'), ('solver',)),
    ('stats_circular.py', ('circular_shift', 'save_raw', 'n_breaks_used'), ()),
    ('plot_decoding.py', (), ()),
    ('plot_play.py', (), ()),
    ('plot_replay.py', (), ()),
    ('parameter_sweep/params.py', (), ()),
    ('parameter_sweep/grid_search.py', CLASSIFIER_HELPERS, ('solver',)),
    ('parameter_sweep/sweep.py', CLASSIFIER_HELPERS, ('solver',)),
    ('parameter_sweep/sweep_train_time.py', CLASSIFIER_HELPERS, ('solver',)),
    ('parameter_sweep/plot_sweep.py', (), ()),
    ('parameter_sweep/plot_train_time.py', ('contour_mask', 'dot_mask'), ()),
]


@pytest.mark.parametrize('script, moved, removed', VM_SCRIPTS)
def test_visuomotor_script(script, moved, removed):
    # ICA: the EOG channels, the default of apply_ica in base.py, are passed explicitly (eog_channels has no default in
    # replay_common.ica.apply_ica), and plot_sources=False keeps the outputs of base.py (no source plots)
    new = statements(ROOT / 'visuomotor' / script, rename={'save_null': 'save_raw'}, skip_syspath=True,
                     drop_keywords=('eog_channels', 'plot_sources') if script in ('preproc_rest.py', 'cut_and_reorder.py') else ())
    orig = statements(COUM / script, drop=moved + removed,
                      transform=VisuomotorCallSites(transpose_preds_array=script == 'replay.py'))
    assert new == orig


def test_visuomotor_ica_kwargs():
    for script in ('preproc_rest.py', 'cut_and_reorder.py'):
        node = next(n for n in ast.parse((ROOT / 'visuomotor' / script).read_text()).body
                    if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'ica_kwargs')
        kwargs = {k.arg: k.value for k in node.value.keywords}
        assert ast.literal_eval(kwargs['eog_channels']) == ('UADC010-2800', 'UADC011-2800')
        assert ast.literal_eval(kwargs['plot_sources']) is False


def test_visuomotor_utils():
    """visuomotor/utils.py: the functions of base.py and osl_utils.py, unchanged, and the helpers of the scripts: one copy
    of each, identical (docstrings and comments aside) to every copy of the scripts with the same version; the other
    versions are tested in test_visuomotor.py"""
    def code(path, name, solver=False):
        tree = ast.parse(Path(path).read_text())
        node = next(n for n in tree.body if (getattr(n, 'name', None) == name) or
                    any(isinstance(t, ast.Name) and t.id == name for t in getattr(n, 'targets', [])))
        for n in ast.walk(node):
            if isinstance(n, ast.FunctionDef) and isinstance(n.body[0], ast.Expr) and \
                    isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:]
        if solver:  # solver=solver, the global solver = 'liblinear' of every script
            for n in ast.walk(node):
                if isinstance(n, ast.keyword) and n.arg == 'solver' and isinstance(n.value, ast.Name):
                    n.value = ast.Constant('liblinear')
        return ast.dump(node, include_attributes=False)

    new = ROOT / 'visuomotor' / 'utils.py'
    verbatim = {SLEARN / 'base.py': ['int_to_unicode', 'add_rest_events_eyetracker', 'rest_events_per_run'],
                COUM / 'osl_utils.py': ['OSL_ALPHA', 'OSL_MATLAB_SEGMENT_LEN', 'OSL_MATLAB_MAX_ITER',
                                        'OSL_MATLAB_MAX_BAD_CHANNELS', 'OSL_SEGMENT_SEC', 'detect_osl_bads_files',
                                        'apply_osl_bads', 'check_channels', 'epochs_bad_mask']}
    for path, names in verbatim.items():
        for name in names:
            assert code(new, name) == code(path, name), name
    copies = {'make_l1_pipeline': ['parameter_sweep/sweep.py', 'parameter_sweep/sweep_train_time.py',
                                   'parameter_sweep/grid_search.py'],
              'fit_label_pipeline': ['parameter_sweep/sweep.py', 'parameter_sweep/sweep_train_time.py',
                                     'parameter_sweep/grid_search.py'],
              'predict_rest': ['parameter_sweep/sweep.py', 'parameter_sweep/sweep_train_time.py',
                               'parameter_sweep/grid_search.py'],
              'transition_matrix': ['play.py', 'replay.py', 'stats_dummy.py', 'parameter_sweep/sweep.py',
                                    'parameter_sweep/sweep_train_time.py'],
              'n_breaks_used': ['stats_circular.py', 'stats_dummy.py']}
    for name, scripts in copies.items():
        for script in scripts:
            assert code(new, name) == code(COUM / script, name, solver=True), f'{name} of {script}'
    defined = [n.name for n in ast.parse(new.read_text()).body if isinstance(n, ast.FunctionDef)]
    assert sorted(defined) == sorted(verbatim[SLEARN / 'base.py'] + verbatim[COUM / 'osl_utils.py'][5:] +
                                     list(copies) + ['scale_samples'])


def test_visuomotor_config():
    for name in ['SESS', 'SUBJS', 'EVENTS_RD', 'EVENTS_SEQ', 'SEQ_LABELS']:
        assert assigned_value(ROOT / 'visuomotor' / 'config.py', name) == assigned_value(SLEARN / 'config.py', name)
    assert len(assigned_value(ROOT / 'visuomotor' / 'config.py', 'SUBJS')) == 32
    # bids_data in the dataset folder, as on the cluster (CLUSTER_ENV of slearn's config.py)
    assert "BIDS = HOME / 'bids_data'" in (ROOT / 'visuomotor' / 'config.py').read_text()


# ---------------------------------------------------------------- Buch et al. 2021, sensor level (slearn data_buch)
BUCH = SLEARN / 'replay' / 'tdlm' / 'data_buch'
BUCH_NEW = ROOT / 'buch' / 'sensor'
BUCH_SCRIPTS = ['buch_preproc_rest.py', 'buch_cut_and_reorder.py', 'buch_play.py', 'buch_replay.py',
                'buch_stats_dummy.py', 'buch_stats_circular.py', 'buch_plot_behav.py', 'buch_plot_decoding.py',
                'buch_plot_play.py', 'buch_plot_replay.py']
# the sign-flip tests of buch_stats_utils.py, now imported from replay_common.stats (_t_stats is named _t_per_lag there)
BUCH_SHARED_STATS = ['N_PERMS', 'ALPHA', '_t_stats', '_sign_flip_t', 'signflip_maxt', '_clusters', 'cluster_signflip']


def imported_names(path):
    """{name: module} of the top-level imports of a module."""
    out = {}
    for n in ast.parse(Path(path).read_text()).body:
        if isinstance(n, ast.ImportFrom):
            out.update({a.asname or a.name: n.module for a in n.names})
        elif isinstance(n, ast.Import):
            out.update({a.asname or a.name: a.name for a in n.names})
    return out


@pytest.mark.parametrize('script', BUCH_SCRIPTS)
def test_buch_script(script):
    assert statements(BUCH_NEW / script) == statements(BUCH / script)


def test_buch_scripts_complete():
    assert sorted(p.name for p in BUCH_NEW.glob('buch_*.py')) == \
        sorted(BUCH_SCRIPTS + ['buch_base.py', 'buch_replay_utils.py', 'buch_stats_utils.py'])
    assert sorted(p.name for p in BUCH.glob('*.py')) == sorted(p.name for p in BUCH_NEW.glob('buch_*.py'))


def test_buch_base():
    assert statements(BUCH_NEW / 'buch_base.py') == statements(BUCH / 'buch_base.py')
    new, orig = imported_names(BUCH_NEW / 'buch_base.py'), imported_names(BUCH / 'buch_base.py')
    assert {k: v for k, v in orig.items() if k != 'percentileofscore'} == new  # unused


def test_buch_replay_utils():
    """Same code, apart from the paths (environment variables BUCH_BIDS and BUCH_DERIV) and the unused imports."""
    paths = ['BUCH_BIDS', 'BUCH_DERIV']
    new = statements(BUCH_NEW / 'buch_replay_utils.py', drop=paths)
    orig = [s for s in statements(BUCH / 'buch_replay_utils.py', drop=['BUCH_DERIV'])
            if not s.startswith("If(test=Compare(left=Call(func=Attribute(value=Name(id='os', ctx=Load()), "
                                "attr='getenv'")]
    assert new == orig
    source = (BUCH_NEW / 'buch_replay_utils.py').read_text()
    assert "BUCH_BIDS = Path(os.environ.get('BUCH_BIDS', '/path/to/buch_dataset'))" in source
    assert "BUCH_DERIV = Path(os.environ.get('BUCH_DERIV', BUCH_BIDS / 'derivatives'))" in source
    new, orig = imported_names(BUCH_NEW / 'buch_replay_utils.py'), imported_names(BUCH / 'buch_replay_utils.py')
    unused = {'op', 'EPOCH_HALF_S', 'DECOD_TMIN', 'DECOD_TMAX'}  # the scripts import them from buch_base
    assert {k: v.replace('replay.tdlm.data_buch.', '') for k, v in orig.items() if k not in unused} == new


def test_buch_stats_utils():
    new = statements(BUCH_NEW / 'buch_stats_utils.py')
    assert new == statements(BUCH / 'buch_stats_utils.py', drop=BUCH_SHARED_STATS)
    imports = imported_names(BUCH_NEW / 'buch_stats_utils.py')
    assert {k: imports[k] for k in ['ALPHA', 'N_PERMS', 'cluster_signflip', 'signflip_maxt']} == \
        dict.fromkeys(['ALPHA', 'N_PERMS', 'cluster_signflip', 'signflip_maxt'], 'replay_common.stats')
    assert 'stats' not in imports  # scipy.stats, used by cluster_signflip only
    # the shared code: as in buch_stats_utils.py, docstrings aside (lags for durations)
    rename = {'_t_stats': '_t_per_lag'}
    orig = statements(BUCH / 'buch_stats_utils.py', rename=rename, transform=StripDocstrings())
    rest = statements(BUCH / 'buch_stats_utils.py', rename=rename, transform=StripDocstrings(),
                      drop=['_t_per_lag'] + BUCH_SHARED_STATS[:2] + BUCH_SHARED_STATS[3:])
    shared = [s for s in orig if s not in rest]
    common = statements(ROOT / 'replay_common' / 'stats.py', transform=StripDocstrings())
    assert len(shared) == len(BUCH_SHARED_STATS)
    for s in shared:
        assert s in common


# ---------------------------------------------------------------- SLURM launchers (slearn bash_files)
SLURM = [('visuomotor', name, f'{name}.sh') for name in
         ['preproc_rest', 'cut_and_reorder', 'play', 'replay', 'stats_dummy', 'stats_circular', 'grid_search',
          'sweep_train_time']] + [('visuomotor', 'sweep', 'parameter_sweep.sh')] + \
        [('buch/sensor', name, f'{name}.sh') for name in
         ['buch_preproc_rest', 'buch_cut_and_reorder', 'buch_play', 'buch_replay', 'buch_stats_dummy',
          'buch_stats_circular']]


def sbatch(path):
    """{option: value} of the #SBATCH lines, and the script run."""
    import re
    text = Path(path).read_text()
    options = dict(re.findall(r'^#SBATCH --([\w-]+)=(\S+)', text, re.M))
    module = re.search(r'^python (?:-m )?(\S+)', text, re.M).group(1)
    return options, module


@pytest.mark.parametrize('folder, name, original', SLURM)
def test_slurm_launcher(folder, name, original):
    """Same resources (job name, CPUs, memory, time, array of subjects) and same script; the logs go to logs/."""
    new, script = sbatch(ROOT / folder / 'slurm' / f'{name}.sbatch')
    orig, module = sbatch(SLEARN / 'bash_files' / original)
    assert new.pop('output').startswith('logs/') and orig.pop('output')
    assert new == orig
    assert script.split('/', 1)[1].removesuffix('.py').replace('/', '.') == \
        module.removeprefix('replay.tdlm.data_coum.').removeprefix('replay.tdlm.data_buch.')
    assert sorted(p.stem for p in (ROOT / folder / 'slurm').glob('*.sbatch')) == \
        sorted(n for f, n, _ in SLURM if f == folder)


# ---------------------------------------------------------------- Buch et al. 2021, source level (Fig. 7)
# the original scripts are not on GitHub: ORIG_BUCH_SOURCE=/path/to/Buch/scripts/final_buch_reproduction
BUCH_SOURCE = Path(os.environ.get('ORIG_BUCH_SOURCE', '/nonexistent'))
BUCH_SOURCE_NEW = ROOT / 'buch' / 'source'
needs_buch_source = pytest.mark.skipif(not (BUCH_SOURCE / 'base_buch.py').exists(),
                                       reason='set ORIG_BUCH_SOURCE to final_buch_reproduction')


def function_dump(path, name, replace=()):
    """ast.dump of a top-level function, after text replacements in its source."""
    text = Path(path).read_text()
    node = next(n for n in ast.parse(text).body if getattr(n, 'name', None) == name)
    code = ast.get_source_segment(text, node)
    for old, new in replace:
        assert old in code, (name, old)
        code = code.replace(old, new)
    return ast.dump(ast.parse(code).body[0], include_attributes=False)


@needs_buch_source
def test_buch_source_base():
    """Same code, apart from the paths, the manual ICA (removed: the paper uses the automatic ICA) and two unused
    constants and import."""
    paths = ['ROOT', 'BIDS', 'SUBJECTS_DIR', 'RESULTS', 'FIGURES']
    removed = ['PAPER_S1A', 'PAPER_FIG2_50MS', 'manual_ica', 'manual_ica_paths']
    new = statements(BUCH_SOURCE_NEW / 'base_buch.py', drop=paths + ['clean_raw'])
    assert new == statements(BUCH_SOURCE / 'base_buch.py', drop=paths + removed + ['clean_raw'])
    manual = '''    if manual_ica():
        f_ica, f_exc = manual_ica_paths(subject, label)
        missing = [f.name for f in (f_ica, f_exc) if not f.exists()]
        if missing:
            raise FileNotFoundError(f"manual ICA: {', '.join(missing)} not found in {f_ica.parent}")
        ica = mne.preprocessing.read_ica(f_ica)
        ica.exclude = json.loads(f_exc.read_text())
        ica.apply(raw)
        return raw
'''
    strip = StripDocstrings()
    new = strip.visit(ast.parse((BUCH_SOURCE_NEW / 'base_buch.py').read_text()))
    new_clean = next(ast.dump(n, include_attributes=False) for n in new.body if getattr(n, 'name', '') == 'clean_raw')
    orig_text = (BUCH_SOURCE / 'base_buch.py').read_text().replace(manual, '')
    orig_clean = next(ast.dump(n, include_attributes=False) for n in strip.visit(ast.parse(orig_text)).body
                      if getattr(n, 'name', '') == 'clean_raw')
    assert new_clean == orig_clean
    orig_imports = imported_names(BUCH_SOURCE / 'base_buch.py')
    assert {k: v for k, v in orig_imports.items() if k != 'plt'} == imported_names(BUCH_SOURCE_NEW / 'base_buch.py')
    text = (BUCH_SOURCE_NEW / 'base_buch.py').read_text()
    for line in ['BIDS = Path(os.environ.get("BUCH_BIDS", "/path/to/buch_dataset"))',
                 'SUBJECTS_DIR = Path(os.environ.get("BUCH_SUBJECTS_DIR", BIDS / "derivatives" / "freesurfer"))',
                 'RESULTS = Path(os.environ.get("BUCH_DERIV", BIDS / "derivatives")) / "source" / "results"',
                 'FIGURES = RESULTS.parent / "figures"']:
        assert line in text


@needs_buch_source
def test_buch_source_level():
    """Same code, apart from the FreeSurfer/FastSurfer paths, the landmarks shipped in landmarks/, and the removed
    --manual-ica option and post-controls stage."""
    new, orig = BUCH_SOURCE_NEW / 'source_level_buch.py', BUCH_SOURCE / 'source_level_buch.py'
    changed = ['FREESURFER_HOME', 'FASTSURFER_HOME', 'fs', 'anatomy', 'landmarks_file', 'main']
    assert statements(new, drop=changed + ['FS_LICENSE', 'LANDMARKS']) == \
        statements(orig, drop=changed + ['add_post_controls'])
    license_ = [('{FS_LICENSE}', '$HOME/license.txt')]
    for name in ['fs', 'anatomy']:
        assert function_dump(new, name, license_) == function_dump(orig, name)
    main_new = function_dump(new, 'main')
    main_orig = function_dump(orig, 'main', [
        (', "post-controls"', ''),
        ('''    ap.add_argument("--manual-ica", action="store_true",
                    help="ICA components chosen by hand (results/reproduction/ica_30)")
''', ''),
        ('''    if args.manual_ica:
        os.environ["BUCH_ICA"] = "manual"
        variant += "_manual_ica"
''', ''),
        (''',
           "post-controls": lambda s: add_post_controls(s, variant)}''', '}')])
    assert main_new == main_orig
    text = new.read_text()
    assert 'FREESURFER_HOME = os.environ.get("FREESURFER_HOME", "/Applications/freesurfer-7.4.1")' in text
    assert 'FASTSURFER_HOME = os.environ.get("FASTSURFER_HOME", "/Applications/FastSurfer2.5.4")' in text
    assert 'manual' not in text and 'post-controls' not in text


@needs_buch_source
def test_buch_source_figures():
    new, orig = BUCH_SOURCE_NEW / 'figure_source_buch.py', BUCH_SOURCE / 'figure_source_buch.py'
    assert statements(new, drop=['VARIANT', 'load']) == statements(orig, drop=['VARIANT', 'load'])
    assert function_dump(new, 'load') == function_dump(orig, 'load', [(
        '''left out "
                  f"(source_level_buch.py --stage post-controls)")''', '''left out (source_level_buch.py)")''')])
    assert 'VARIANT = "source_signed"' in new.read_text()  # Fig. 7: signed sources, automatic ICA
    assert {k: v for k, v in imported_names(orig).items() if k != 'sys'} == imported_names(new)
    new, orig = BUCH_SOURCE_NEW / 'coreg_check_buch.py', BUCH_SOURCE / 'coreg_check_buch.py'
    assert statements(new) == statements(orig) and imported_names(new) == imported_names(orig)


def test_buch_source_landmarks(monkeypatch, tmp_path):
    """The landmarks clicked for sub-06 are shipped with the code, and used when BUCH_SUBJECTS_DIR has none."""
    import importlib
    import sys
    mne = pytest.importorskip('mne')
    monkeypatch.syspath_prepend(str(BUCH_SOURCE_NEW))
    monkeypatch.setenv('BUCH_SUBJECTS_DIR', str(tmp_path))
    for name in ['base_buch', 'source_level_buch']:
        sys.modules.pop(name, None)
    slb = importlib.import_module('source_level_buch')
    try:
        assert slb.CLICKED_COREG == ('06',)
        f = slb.landmarks_file('06')
        assert f == BUCH_SOURCE_NEW / 'landmarks' / 'sub-06-fiducials.fif'
        points = mne.io.read_fiducials(f)[0]
        assert sorted(p['ident'] for p in points) == [1, 2, 3]  # LPA, nasion, RPA
        (tmp_path / 'sub-06' / 'bem').mkdir(parents=True)
        (tmp_path / 'sub-06' / 'bem' / 'sub-06-fiducials.fif').write_bytes(f.read_bytes())
        assert slb.landmarks_file('06') == tmp_path / 'sub-06' / 'bem' / 'sub-06-fiducials.fif'
    finally:
        for name in ['base_buch', 'source_level_buch']:
            sys.modules.pop(name, None)
