#!/bin/bash
#SBATCH --job-name=circ_shift
#SBATCH --output=logs/circ_shift_%A_%a.log
#SBATCH --partition=htc
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --array=0-31
# one array task per subject: 0-31 = the 32 entries of SUBJS in config.py
# (logs/ must exist before sbatch)

# REPLAY_CODE: the final_reproduction_scripts folder; REPLAY_VENV: its Python environment (see README.md)
SCRIPTS_DIR=${REPLAY_CODE:?set REPLAY_CODE}/visuomotor
ENV_DIR=${REPLAY_VENV:?set REPLAY_VENV}
# folder of the dataset, with bids_data/ (see config.py)
export VISUOMOTOR_ROOT=${VISUOMOTOR_ROOT:?set VISUOMOTOR_ROOT}
echo "VISUOMOTOR_ROOT is set to: $VISUOMOTOR_ROOT"

echo "Activating virtual environment"
source $ENV_DIR/bin/activate
which python

# no display on the nodes
export MPLBACKEND=Agg

echo "Running task $SLURM_ARRAY_TASK_ID on $SLURM_CPUS_PER_TASK CPUs"
python $SCRIPTS_DIR/stats_circular.py

echo "Job completed"
