#!/bin/bash
#SBATCH -J toygrid
#SBATCH -o toygrid_%j.log
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
# One job runs every unfinished task of toy_grid.py, WORKERS at a time (2 BLAS threads each).
# Safe to resubmit: finished tasks are skipped. Submit from the folder that holds toy_grid.py.
PY=${PY:-/var/tmp/na658/unlearn-env/bin/python}
WORKERS=${WORKERS:-32}
OUT=${OUT:-/var/tmp/na658/toy_grid_out}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$SLURM_SUBMIT_DIR"
hostname; date
$PY -W ignore toy_grid.py pool --workers "$WORKERS" --out "$OUT" "$@"
date
