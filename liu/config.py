import json
import os
from pathlib import Path

# data root: TDLM_DATA_ROOT environment variable, holding data/ (the BIDS dataset) and where the results are written
path_root = Path(os.environ.get('TDLM_DATA_ROOT', '/path/to/REPRODUCTION'))
path_data = path_root / 'data'
path_preprocessed = Path(os.environ.get('TDLM_PREPROCESSED', path_root / 'preprocessed'))
# localizer epochs read by 02 and the sweep: TDLM_EPOCHS environment variable, else path_preprocessed
path_epochs = Path(os.environ.get('TDLM_EPOCHS', path_preprocessed))
path_ica = path_preprocessed / 'ica'  # one ICA (-ica.fif) and one table of components (.tsv) per file
# parents of the stats and figures folders (<path_stats_root>/<results_folder>/, see load_params); the ICA review
# figures of 01_preprocessing.py go to <path_outputs_root>/ica/
path_stats_root = path_root / 'stats'
path_outputs_root = path_root / 'figures'
results_folder = 'final_outputs'

# start (s) of the stimulus epochs of the localizer, in 01 and 02b
epochs_specific_tmin = -0.2

ch_type = 'mag' # sensors of the classifiers
decoding_cv = None # folds of the decoding curve of 02 (stratified k-fold); None = leave-one-out

# rest recordings decoded by 02, {name: trigger}, each from its trigger to 5 min after
rest_recordings = {'post_rest': 88, 'pre_rest': 87}
# rest analyses of 03 and the nulls, {period: {analysis: recording}}; the sequenceness of a period is the mean of the
# sequenceness of its analyses, each with its own transition matrix (rest_transitions)
rest_periods = {'pre': {'pre_rest': 'pre_rest'}, 'post': {'post_rest': 'post_rest'}}


# participants whose learned sequences differ from ACGD/HEBF, from the classifier order of the original analysis
rest_sequences = {'sub-07': ('DCFA', 'GBEH'), 'sub-22': ('DCFA', 'GBEH')}


def rest_transitions(participant):
    """Get the transition matrix of every rest analysis of rest_periods, {analysis: (n_states, n_states)}."""
    from utils import transition_matrix
    tf = transition_matrix(*rest_sequences.get(participant, ('ACGD', 'HEBF')))
    return {'pre_rest': tf, 'post_rest': tf}


# reordered localizer (02b_reordering.py) analysed by 03, the nulls, the sweep and the figures
run_reordered = True


def reordered_transitions(participant):
    """Get the transition matrix of the reordered localizer."""
    from utils import transition_matrix
    return transition_matrix()


def reordered_sequence(participant):
    """Get the order of the states imposed on the reordered localizer (ACGD, then HEBF)."""
    return [1, 3, 7, 4, 8, 5, 2, 6]


participants = [#"sub-01", #subject 1 wasn't in the original study
                "sub-04",
                "sub-06",
                "sub-07",
                "sub-08",
                "sub-09",
                "sub-10",
                "sub-11",
                "sub-12",
                "sub-13",
                "sub-14",
                "sub-15",
                "sub-16",
                "sub-17",
                "sub-18",
                "sub-21",
                "sub-22",
                "sub-23",
                "sub-25",
                "sub-26",
                "sub-27",
                "sub-28"]

# Participants run by 01, 02 and 03: all of participants, or only those of the TDLM_SUBJS environment variable
# (comma-separated), to rerun some participants after re-preprocessing them, e.g.
#     TDLM_SUBJS=sub-09 python 02_classifier_training.py
# The files written across participants (group_*.pkl and the group figures) are only rewritten when all of them run
run_participants = os.getenv('TDLM_SUBJS', '').replace(' ', '').split(',') if os.getenv('TDLM_SUBJS') else participants
if [s for s in run_participants if s not in participants]:
    raise ValueError(f"TDLM_SUBJS must be in participants, not {[s for s in run_participants if s not in participants]}")


# ===== analysis parameters of 02 and 03 =====
# The parameters of the analysis, for every script and every Liu figure (Figs. 2, 3 and 6b). Results go to
# <path_stats_root>/<results_folder>/ and figures to <path_outputs_root>/<results_folder>/. The effect of each parameter
# on its own is tested by params_sweep/sweep.py
PARAMS = dict(
    tpeak=0.200,            # decoding time (s) of the classifiers, or 'group' = the peak of the decoding curve
                            # averaged across participants...
    tpeak_window=(0.0, 0.5),  # ...within this window
    tfix=-0.150,              # time (s) of the null samples, relative to the cue
    null_cues='upright',          # cues of the null samples of the rest classifiers: 'all' (every trial) or 'upright'
                            # (trials with an upright image, one per training trial as in 02b)
    l1_lambda=0.003,         # L1 penalty of the one-vs-rest classifiers, C = 1 / (l1_lambda * n_samples)
    solver='saga',            # solver of the one-vs-rest classifiers
    scaler='scalefunc',     # scaling of the data: 'standard' (StandardScaler in each classifier) or 'scalefunc'
                            # (each data set divided by the 95th percentile of its absolute values, see
                            # utils.scale_samples)
    class_weight=None,  # class_weight of the one-vs-rest classifiers: 'balanced' or None
    rest_mad=7,             # artifact_to_zero on the rest data: values above rest_mad MADs of their channel
                            # are set to 0; None = not applied
    rest_mad_window=10,     # ...with rest_mad_window samples around each of them
    bad_segments='nan',       # bad segments (BAD_ annotations of 01) of the rest data, in the probabilities: 'nan'
                            # (left out of the TDLM regression, see utils.compute_1step_alpha) or None (kept). With
                            # 'nan', the trials of the reordered localizer overlapping them are also left out
    # TDLM, the same for the real curves and the nulls (which use n_shuf=0)
    n_shuf=1000, max_lag=50, alpha_freq=10, max_true_trans=None,
    reordered_alpha_freq=None,  # alpha_freq of the TDLM on the reordered localizer; None = no alpha control
)


def write_params(fname, params):
    """Write params as JSON to fname through a temporary file: processes started together never read it half written."""
    tmp = fname.with_name(f'{fname.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(params, indent=2))
    os.replace(tmp, fname)


def load_params(write=False):
    """Get the parameters of the analysis (PARAMS) and the stats and figures folders.

    The parameters are recorded in <path_stats>/params.json: a folder never mixes results computed with different
    parameters. 02_classifier_training.py, the first script of the analysis, runs with write=True and records the
    current parameters; the scripts that read its results raise an error when they differ from the recorded ones.

    Returns:
        P, path_stats, path_outputs
    """
    P = dict(PARAMS)
    if P['scaler'] not in ('standard', 'scalefunc'):
        raise ValueError(f"scaler must be 'standard' or 'scalefunc', not {P['scaler']!r}")
    if P['class_weight'] not in ('balanced', None):
        raise ValueError(f"class_weight must be 'balanced' or None, not {P['class_weight']!r}")
    if P['bad_segments'] not in ('nan', None):
        raise ValueError(f"bad_segments must be 'nan' or None, not {P['bad_segments']!r}")
    if P['rest_mad'] is not None and P['rest_mad_window'] is None:
        raise ValueError("rest_mad_window must be set when rest_mad is")
    if isinstance(P['tpeak'], str) and P['tpeak'] != 'group':
        raise ValueError(f"tpeak must be 'group' or a time in s, not {P['tpeak']!r}")
    if P['null_cues'] not in ('all', 'upright'):
        raise ValueError(f"null_cues must be 'all' or 'upright', not {P['null_cues']!r}")

    path_stats = path_stats_root / results_folder
    path_outputs = path_outputs_root / results_folder
    path_stats.mkdir(parents=True, exist_ok=True)
    path_outputs.mkdir(parents=True, exist_ok=True)
    print(f"config: data in {path_root}, results in {path_stats}")
    if run_participants != participants:
        print(f"config: only {run_participants} (TDLM_SUBJS)")

    fname = path_stats / 'params.json'
    current = json.loads(json.dumps(P))  # tuples become lists, as when read back
    saved = json.loads(fname.read_text()) if fname.exists() else None
    if saved is not None and saved != current:
        diff = {k: (saved.get(k), current.get(k)) for k in set(saved) | set(current) if saved.get(k) != current.get(k)}
        if not write:
            raise RuntimeError(f"The results in {path_stats} were computed with other parameters, {{name: (recorded, "
                               f"now)}}: {diff}\nRun the analysis again from 02_classifier_training.py.")
        print(f"config: parameters changed since the results in {path_stats}, {{name: (recorded, now)}}: {diff}")
    if saved != current:
        write_params(fname, current)
    return P, path_stats, path_outputs
