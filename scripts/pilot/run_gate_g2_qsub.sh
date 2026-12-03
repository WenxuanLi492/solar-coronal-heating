#!/bin/bash -l
#$ -N pilot_g2_audit
#$ -pe omp 8
#$ -l h_rt=02:00:00
#$ -j y
#$ -V

set -euo pipefail
umask 077

: "${CORONAL_ROOT:?Set CORONAL_ROOT before submitting (e.g. source activate_env.sh && qsub -V ...)}"
source "${CORONAL_ROOT}/activate_env.sh"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "=== Starting Gate G2 Calibration & VDF Audit at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/pilot/02_calibrate_moments_and_vdf.py"

echo "=== Starting 8-Member Ballistic-PFSS Connectivity Audit at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/pilot/03_pfss_connectivity_audit.py"

chmod -R go-rwx "${CORONAL_ROOT}/runs" "${CORONAL_ROOT}/logs"
echo "=== ALL GATE G2 AUDITS COMPLETED SUCCESSFULLY AT $(date -u) ==="
