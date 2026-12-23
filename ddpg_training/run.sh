#!/usr/bin/env bash
set -euo pipefail
ddpg_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ddpg_root"
export PYTHONPATH="$ddpg_root/paper_training/.deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 -m ddpg_training "$@"
