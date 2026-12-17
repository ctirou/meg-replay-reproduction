#!/bin/bash
# Source-level analysis of the Buch dataset (Fig. 7), automatic ICA as in the paper: about 10-11 h with 8 participants
# in parallel (the anatomy stage, if BUCH_SUBJECTS_DIR is not already filled, takes hours per participant).
#
#     BUCH_BIDS=/path/to/ds006502 bash run_source.sh      # log: $BUCH_DERIV/source/log_source.txt
set -e
cd "$(dirname "$0")"
: "${BUCH_BIDS:?set BUCH_BIDS}"
OUT=${BUCH_DERIV:-$BUCH_BIDS/derivatives}/source
mkdir -p "$OUT"
{
  echo "start $(date)"
  python source_level_buch.py --stage anatomy --all         # skipped where the anatomy exists
  python source_level_buch.py --stage coreg --all
  python source_level_buch.py --all --n-jobs 8
  echo "source stage done at $(date)"
  python figure_source_buch.py                              # Fig. 7, and stats.txt
  python source_level_buch.py --group                       # control figures
  echo "done at $(date)"
} > "$OUT/log_source.txt" 2>&1
