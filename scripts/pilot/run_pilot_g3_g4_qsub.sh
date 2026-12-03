#!/bin/bash -l
#$ -N pilot_g3_g4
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

echo "=== Starting Pilot Energy-Budget Closure, 1D ODE & Gate G3-G4 Run at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/pilot/04_run_pilot_closure_and_model.py"

chmod -R go-rwx "${CORONAL_ROOT}/runs" "${CORONAL_ROOT}/logs"
echo "=== PILOT CLOSURE & MODEL RUN COMPLETED SUCCESSFULLY AT $(date -u) ==="
