#!/bin/bash -l
#$ -N cat_g5_freeze
#$ -pe omp 2
#$ -l h_rt=00:30:00
#$ -j y
#$ -V

set -euo pipefail
umask 077

: "${CORONAL_ROOT:?Set CORONAL_ROOT before submitting}"
source "${CORONAL_ROOT}/activate_env.sh"

echo "=== Starting Gate G5 Blind Mask Freeze on $(hostname) at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/catalog/03_freeze_blind_masks_g5.py"
chmod -R go-rwx "${CORONAL_ROOT}/runs/catalog_g5" "${CORONAL_ROOT}/logs"
echo "=== Completed Gate G5 Blind Mask Freeze at $(date -u) ==="
