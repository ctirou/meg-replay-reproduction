#!/bin/bash
#SBATCH --job-name=buch_preproc
#SBATCH --output=logs/buch_preproc_%A_%a.log
#SBATCH --partition=htc
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
#SBATCH --array=0-30
# one array task per subject: 0-30 = the 31 subjects of BUCH_SUBJS in buch_replay_utils.py
# (logs/ must exist before sbatch)

# REPLAY_CODE: the final_reproduction_scripts folder; REPLAY_VENV: its Python environment (see README.md)
SCRIPTS_DIR=${REPLAY_CODE:?set REPLAY_CODE}/buch/sensor
ENV_DIR=${REPLAY_VENV:?set REPLAY_VENV}
# the BIDS dataset (OpenNeuro ds006502); the results go to $BUCH_BIDS/derivatives, or to BUCH_DERIV if it is set
export BUCH_BIDS=${BUCH_BIDS:?set BUCH_BIDS}
echo "BUCH_BIDS is set to: $BUCH_BIDS"

echo "Activating virtual environment"
source $ENV_DIR/bin/activate
which python

# no display on the nodes
export MPLBACKEND=Agg

echo "Running task $SLURM_ARRAY_TASK_ID on $SLURM_CPUS_PER_TASK CPUs"
python $SCRIPTS_DIR/buch_preproc_rest.py

echo "Job completed"
