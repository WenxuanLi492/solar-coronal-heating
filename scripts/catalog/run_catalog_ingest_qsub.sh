#!/bin/bash -l
#$ -N cat_g5_ingest
#$ -pe omp 4
#$ -l h_rt=02:00:00
#$ -j y
#$ -V

set -euo pipefail
umask 077

: "${CORONAL_ROOT:?Set CORONAL_ROOT before submitting}"
source "${CORONAL_ROOT}/activate_env.sh"

echo "=== Starting Gate G5 E10-E24 Catalog Ingestion on $(hostname) at $(date -u) ==="
python3 "${CORONAL_ROOT}/scripts/catalog/01_ingest_catalog_e10_e24.py"
echo "=== Completed Gate G5 E10-E24 Catalog Ingestion at $(date -u) ==="
