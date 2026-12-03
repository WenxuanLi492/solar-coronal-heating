#!/bin/bash -l
#$ -N cat_g6_verdict
#$ -pe omp 4
#$ -l h_rt=00:45:00
#$ -j y
#$ -V

set -euo pipefail
umask 077

: "${CORONAL_ROOT:?Set CORONAL_ROOT before submitting}"
source "${CORONAL_ROOT}/activate_env.sh"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Starting Gate G6 Hierarchical Verdict & LOEO Synthesis on $(hostname) at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/catalog/05_hierarchical_verdict_and_loeo.py"
chmod -R go-rwx "${CORONAL_ROOT}/runs/catalog_g6" "${CORONAL_ROOT}/logs"
echo "=== Completed Gate G6 Hierarchical Verdict & LOEO Synthesis at $(date -u) ==="
