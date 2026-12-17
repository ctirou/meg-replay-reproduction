# Can magnetoencephalography detect awake replay in humans?

Code of the paper "Can magnetoencephalography detect awake replay in humans? Validated methods find no robust
evidence during awake rest". It reproduces the replay analyses of three published datasets and applies them to a new
one:

| Folder | Dataset | Method |
|---|---|---|
| `liu/` | Liu et al. (2019), structure learning, n = 21 | TDLM |
| `visuomotor/` | new visuomotor sequence learning dataset, n = 32 | TDLM |
| `kurth_nelson/` | Kurth-Nelson et al. (2016), planning, n = 12 (18 sessions) | correlation sequenceness and TDLM |
| `buch/sensor/` | Buch et al. (2021), OpenNeuro ds006502, n = 31, MEG sensors | Buch et al. replay detection |
| `buch/source/` | the same, in source space (LCMV, Brainnetome regions) | Buch et al. replay detection |
| `replay_common/` | functions shared by the datasets: OSL-like bad channel and segment detection, ICA, scaling, TDLM with alpha control, sign-flip and permutation statistics, figure helpers | |

Each dataset folder keeps the scripts of the original analysis, step by step; the functions used by more than one
dataset are in `replay_common` and imported from there.

## Figures

| Figure | Computed by | Drawn by |
|---|---|---|
| 2, Liu row | `liu/01` to `04b` | `liu/plots/decoding_plot_fig2.py` (a), `reordered_plot_fig2.py` (b), `replay_plot_fig2.py` (c) |
| 2, Visuomotor row | `visuomotor/preproc_rest.py` to `stats_circular.py` | `visuomotor/plot_decoding.py` (a), `plot_play.py` (b), `plot_replay.py` (c) |
| 2, Buch row | `buch/sensor/buch_cut_and_reorder.py` to `buch_stats_circular.py` | `buch/sensor/buch_plot_decoding.py` (a), `buch_plot_play.py` (b), `buch_plot_replay.py` (c) |
| 3 | `liu/params_sweep/sweep.py` | `liu/params_sweep/plot_sweep_final.py` |
| 4 | `visuomotor/parameter_sweep/sweep.py` | `visuomotor/parameter_sweep/plot_sweep.py` |
| 5, 6a | `kurth_nelson/run_sessions.py` | `kurth_nelson/final_figure.py` |
| 6b | `liu/params_sweep/sweep_train_time.py` | `liu/plots/plot_train_time_liu.py` |
| 6c | `visuomotor/parameter_sweep/sweep_train_time.py` | `visuomotor/parameter_sweep/plot_train_time.py` |
| 7 | `buch/source/source_level_buch.py` | `buch/source/figure_source_buch.py` |

Every Liu result (Figs. 2, 3 and 6b) uses the parameters of `PARAMS` in `liu/config.py` (those of the variant
`final_figure2` of the original code), and is written to the folder `results_folder` of `liu/config.py`.

## Installation

Tested with Python 3.13.7 on macOS (the Liu analysis also with Python 3.12.8). `pyproject.toml` pins the package versions of the cluster environment of the
original Liu analysis (`requirements-cluster.txt` of its repository).

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

`replay_common` is installed as a package; the scripts of each dataset import their own modules from their folder, and
run from any directory (`python liu/03_replay.py`).

The Buch source level also needs:
- for its anatomy stage only (the cortical surfaces, BEM and atlas labels of each participant): FreeSurfer 7.4.1
  (`FREESURFER_HOME`, licence file in `FS_LICENSE`), FastSurfer 2.5.4 (`FASTSURFER_HOME`) and the Brainnetome atlas
  FreeSurfer files (`lh.BN_Atlas.gcs`, `rh.BN_Atlas.gcs`, `BN_Atlas_subcortex.gca`, `BN_Atlas_246_LUT.txt`) in
  `$BUCH_SUBJECTS_DIR/BN_Atlas`;
- for the coregistration check figures (`coreg_check_buch.py`) and the landmark clicking window:
  `pip install -e ".[coreg]"`.

## Data and environment variables

The scripts find the data, and write their results, through environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `TDLM_DATA_ROOT` | `liu/` | folder holding `data/` (the BIDS dataset); the preprocessed data go to `preprocessed/` in it, the results to `stats/<results_folder>/` and `figures/<results_folder>/` (`results_folder` of `liu/config.py`), the ICA review figures to `figures/ica/` |
| `TDLM_ICA_MODE` | `liu/01_preprocessing.py` | `manual` (default: the ICA solutions and the tables of components removed by hand, in `<TDLM_PREPROCESSED>/ica`), `auto` (components flagged automatically) or `review` (interactive review) |
| `TDLM_PREPROCESSED`, `TDLM_EPOCHS`, `TDLM_SUBJS` | `liu/` | optional: preprocessed data folder (default `<TDLM_DATA_ROOT>/preprocessed`), epochs folder (default the preprocessed data folder), comma-separated participants to run with 01 to 03 |
| `VISUOMOTOR_ROOT` | `visuomotor/` | folder holding `bids_data/` (results in `bids_data/derivatives`) and `all_logs/` |
| `KN_RAW`, `KN_OUT` | `kurth_nelson/` | the raw recordings (OSF project pa958, archives extracted: `YYYYMMDD/*.ds`) and the output folder (default `kurth_nelson/output`) |
| `BUCH_BIDS` | `buch/` | the BIDS dataset (OpenNeuro ds006502) |
| `BUCH_DERIV` | `buch/` | results (default `$BUCH_BIDS/derivatives`; the source level writes to `$BUCH_DERIV/source`) |
| `BUCH_SUBJECTS_DIR` | `buch/source/` | FreeSurfer anatomy (default `$BUCH_BIDS/derivatives/freesurfer`) |
| `REPLAY_CODE`, `REPLAY_VENV` | `*/slurm/*.sbatch` | this folder and its Python environment, on the cluster |

The behavioural files and session table of the Kurth-Nelson dataset are in `kurth_nelson/data`.

## Running the analyses

The commands below run from this folder, with the environment activated (`source .venv/bin/activate`). On a
workstation each script processes all participants in turn. On a SLURM cluster, the launchers of `*/slurm` run
one participant per array task (`mkdir logs; sbatch liu/slurm/04a_null_dummy_clf.sbatch`), with the resources of the
original runs. The launchers need `REPLAY_CODE`, `REPLAY_VENV` and the data variables of their dataset set in the shell
that runs `sbatch`; the Liu ones run the 21 participants (`--array=0-20`) and check that the results folder of
`liu/config.py` holds the results of 02 to 03.

### Liu et al. (2019)

```bash
export TDLM_DATA_ROOT=/path/to/liu
python liu/01_preprocessing.py         # filtering, bad channels and segments, ICA, epochs (TDLM_ICA_MODE)
python liu/02_classifier_training.py   # classifiers, decoding accuracy, rest probabilities
python liu/02b_reordering.py           # localizer trials reordered as the learned sequences ("play")
python liu/03_replay.py                # TDLM sequenceness, state permutations
python liu/04a_null_dummy_clf.py       # dummy-classifier null (slurm/04a_null_dummy_clf.sbatch)
python liu/04b_null_circular_shift.py  # circular-shift null (slurm/04b_null_circular_shift.sbatch)
python liu/plots/decoding_plot_fig2.py; python liu/plots/reordered_plot_fig2.py; python liu/plots/replay_plot_fig2.py
```

The sweeps (Figs. 3 and 6b) use the same parameters: `params_sweep/sweep.py` then `params_sweep/plot_sweep_final.py`,
and `params_sweep/sweep_train_time.py` then `plots/plot_train_time_liu.py`. The default ICA mode, `manual`, applies the
ICA solutions and the components removed by hand saved in `<TDLM_PREPROCESSED>/ica`; without them, use
`TDLM_ICA_MODE=review` (fitted, then reviewed interactively) or `auto`.

### Visuomotor dataset

```bash
export VISUOMOTOR_ROOT=/path/to/visuomotor
python visuomotor/preproc_rest.py      # OSL bad channels and segments, filtering, ICA; rest recordings and breaks
python visuomotor/cut_and_reorder.py   # task epochs, and the play data: 200 ms of each sequence trial, from 100 ms
                                       # after the stimulus, end to end
python visuomotor/get_iaf.py           # individual alpha frequency
python visuomotor/parameter_sweep/grid_search.py; python visuomotor/parameter_sweep/grid_search.py collect
python visuomotor/play.py; python visuomotor/replay.py
python visuomotor/stats_dummy.py; python visuomotor/stats_circular.py
python visuomotor/plot_decoding.py; python visuomotor/plot_play.py; python visuomotor/plot_replay.py
python visuomotor/parameter_sweep/sweep.py; python visuomotor/parameter_sweep/plot_sweep.py                # Fig. 4
python visuomotor/parameter_sweep/sweep_train_time.py; python visuomotor/parameter_sweep/plot_train_time.py  # Fig. 6c
```

The grid search (`slurm/grid_search.sbatch`, 384 array tasks) selects the classifier parameters of `play.py`,
`replay.py`, the nulls and the sweeps: its `collect` step writes `grid_search-01.csv`, which these scripts read.

### Kurth-Nelson et al. (2016)

```bash
export KN_RAW=/path/to/kurth_nelson/raw
python kurth_nelson/run_sessions.py 8   # per session: classifiers, sequenceness; output/sessionNN.npz
python kurth_nelson/final_figure.py     # Figs. 5 and 6a
```

### Buch et al. (2021), sensor level

```bash
export BUCH_BIDS=/path/to/ds006502
cd buch/sensor
python buch_cut_and_reorder.py   # practice run: filtering, ICA, keypress epochs, ZCA whitening per block, play data
python buch_preproc_rest.py      # pre-, inter-practice and post-training rest
python buch_replay.py            # decoder selection, replay detection in the rests
python buch_play.py              # replay detection in the play data
python buch_stats_dummy.py       # dummy-decoder null (SLURM limit: 7 days on 32 CPUs per participant)
python buch_stats_circular.py    # circular-shift null (SLURM limit: 12 h on 32 CPUs per participant)
python buch_plot_decoding.py; python buch_plot_play.py; python buch_plot_replay.py
```

`buch_plot_behav.py` plots the learning curves.

### Buch et al. (2021), source level

```bash
export BUCH_BIDS=/path/to/ds006502
bash buch/source/run_source.sh   # anatomy (skipped where it exists), coregistration, beamformers, decoders, replay,
                                 # Fig. 7 (figure_source_buch.py, with stats.txt) and control figures
```

With the anatomy already computed, the analysis takes 10-11 h with 8 participants in parallel. The ICA components are
selected automatically. The coregistration fits the MEG coils on the BrainSight coil positions of the original MRIs; for
sub-06, whose BrainSight points do not match its MRI, the coils are placed from landmarks clicked on the scalp, which
are in `buch/source/landmarks`. `coreg_check_buch.py` draws one check figure per participant.

## Tests

```bash
.venv/bin/python -m pytest tests
```

`test_replay_common.py` and `test_visuomotor.py` check, on synthetic data, that the shared functions give the same
results as every original copy they replace. `test_ports.py` compares each script with the original one, statement by
statement; it needs the original code:

```bash
ORIG_LIU_REPO=/path/to/TDLM-repro_Liu-2019 ORIG_SLEARN_REPO=/path/to/slearn \
ORIG_BUCH_SOURCE=/path/to/final_buch_reproduction .venv/bin/python -m pytest tests
```

## Differences from the original code

The computations are those of the original code; the changes are:

- every function used by more than one dataset is in `replay_common`, and the star imports are replaced by explicit
  ones; unused imports are removed;
- paths come from environment variables instead of being written in the code;
- Liu: sub-01 is left out, as in the original study and code (n = 21); the variants are removed: `PARAMS` holds the
  parameters of `final_figure2`, the variant of every Liu figure, and the results go to the folder `results_folder` of
  `liu/config.py`; the data folders are `preprocessed/`, `stats/` and `figures/` (the ICA review figures in
  `figures/ica/`); the ICA uses the saved components by default (`TDLM_ICA_MODE=manual`) instead of opening the
  interactive review; the figure 2 scripts are named `*_fig2.py`; the parameter sweep no longer tests the proportion
  of null samples (`null_ratio`), every null sample being kept as in the analysis; the train-time figure uses the
  state-permutation cluster test on the group-mean sequenceness only (the t-value option is removed);
- visuomotor: the helpers that were copied in several scripts are in `visuomotor/utils.py`, one copy each;
- Kurth-Nelson: the sweep map is saved as `final_sweep_map.pdf`;
- Buch source level: only the automatic ICA (the option to apply components chosen by hand is removed), and the
  stage that completed results computed before the post-training controls existed is removed; `source_day23_buch.py`,
  which is not part of the paper, is not included.

## Reproducibility

The analyses are deterministic, except for the Kurth-Nelson classifiers: `LogisticRegression(solver='liblinear')`
draws the coordinate order of its L1 solver from NumPy's global random generator, which the original code does not
seed. Two runs differ by about 1e-5 in sequenceness, which moves the sign-flip p value of the correlation measure
between .012 and .013.
