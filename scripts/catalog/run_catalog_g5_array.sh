#!/bin/bash -l
#$ -N cat_g5_array
#$ -pe omp 4
#$ -l h_rt=02:00:00
#$ -j y
#$ -V

set -euo pipefail
umask 077

: "${CORONAL_ROOT:?Set CORONAL_ROOT before submitting (source activate_env.sh && qsub -V -t 1-15 ...)}"
source "${CORONAL_ROOT}/activate_env.sh"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Starting Gate G5 Array Task ${SGE_TASK_ID} on $(hostname) at $(date -u) ==="
test -f "${CORONAL_ROOT}/runs/catalog_g5/gate_g5_ingest_manifest.json"
python3 "${CORONAL_ROOT}/scripts/catalog/02_calibrate_and_pfss_array.py" --task-id "${SGE_TASK_ID}"

chmod go-rwx "${CORONAL_ROOT}/runs/catalog_g5"/*"E$((9 + SGE_TASK_ID))"* 2>/dev/null || true
echo "=== Completed Gate G5 Array Task ${SGE_TASK_ID} at $(date -u) ==="
