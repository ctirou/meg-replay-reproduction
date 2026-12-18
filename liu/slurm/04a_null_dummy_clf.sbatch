#!/bin/bash
#SBATCH --job-name=dummy_clf
#SBATCH --output=logs/dummy_clf_%A_%a.log
#SBATCH --error=logs/dummy_clf_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=20G
#SBATCH --array=0-20
# one array task per participant: 0-20 = the 21 entries of participants in config.py
# 1st participant took 1h03 and ~5 GB with 20 CPUs; time and memory leave margin for the other participants
# (logs/ must exist before sbatch)

# REPLAY_CODE: the final_reproduction_scripts folder; REPLAY_VENV: its Python environment (see README.md)
SCRIPTS_DIR=${REPLAY_CODE:?set REPLAY_CODE}/liu
ENV_DIR=${REPLAY_VENV:?set REPLAY_VENV}

# root of preprocessed/ and stats/<results_folder>/, written by 01_preprocessing.py to 03_replay.py
export TDLM_DATA_ROOT=${TDLM_DATA_ROOT:?set TDLM_DATA_ROOT}
echo "TDLM_DATA_ROOT is set to: $TDLM_DATA_ROOT"

echo "Activating virtual environment"
source $ENV_DIR/bin/activate
which python

# results folder of config.py (stats/<results_folder> in TDLM_DATA_ROOT), read from the
# config.py of REPLAY_CODE: the same results_folder and participants as the local run
PATH_STATS=$(cd "$SCRIPTS_DIR" && python -c "import config; print(config.path_stats_root / config.results_folder)")
[ -d "$PATH_STATS" ] || { echo "No data in $PATH_STATS: run 02_classifier_training.py to 03_replay.py first"; exit 1; }
echo "Results in: $PATH_STATS"

# no display on the nodes
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg
# joblib already parallelises over the CPUs; keep numpy/BLAS single-threaded to avoid oversubscription
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "Running task $SLURM_ARRAY_TASK_ID on $SLURM_CPUS_PER_TASK CPUs"
python $SCRIPTS_DIR/04a_null_dummy_clf.py

echo "Job completed"
