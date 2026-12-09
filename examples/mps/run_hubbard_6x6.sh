#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
output=${1:-$(mktemp -d "${TMPDIR:-/tmp}/hubbard_6x6.XXXXXX")}
echo "Output directory: $output"
exec "${PYTHON:-python3}" examples/mps/hubbard_2d_dmrg.py \
  --grow-rows --lx 6 --ly 6 --hopping 1 --onsite-u 4 --max-bond 30 --nsweeps 160 --energy-tol 1e-6 --energy-only \
  --output "$output"
