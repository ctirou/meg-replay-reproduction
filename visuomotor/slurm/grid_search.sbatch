#!/bin/bash
#SBATCH --job-name=grid_search
#SBATCH --output=logs/grid_search_%A_%a.log
#SBATCH --partition=htc
#SBATCH --cpus-per-task=5
#SBATCH --mem=15G
#SBATCH --time=0-06:00:00
#SBATCH --array=0-383
# one array task per (subject, chunk of the parameter combinations): 0-383 = the 32 subjects of SUBJS in config.py
# x the N_CHUNKS = 12 chunks of grid_search.py; chunks already computed are skipped, so the job can be resubmitted to
# fill in missing ones. When every task is done, build the table (grid_search-01.csv, read by get_best_params):
#   python grid_search.py collect
# or submit it to run after the array:
#   jid=$(sbatch --parsable grid_search.sbatch)
#   sbatch --dependency=afterany:$jid --partition=htc --mem=15G --time=0-01:00:00 \
#       --wrap "source $REPLAY_VENV/bin/activate; python $REPLAY_CODE/visuomotor/parameter_sweep/grid_search.py collect"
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
python $SCRIPTS_DIR/parameter_sweep/grid_search.py

echo "Job completed"
