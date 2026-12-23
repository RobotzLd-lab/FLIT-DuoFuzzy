#!/usr/bin/env bash
set -euo pipefail
pa2_v2_training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
pa2_v2_root="$pa2_v2_training_dir"
while [[ ! -d "$pa2_v2_root/ompl/pdt" || ! -d "$pa2_v2_root/ddpg_training" ]]; do
  [[ "$pa2_v2_root" != / ]] || { printf 'Cannot locate ws_fuzzy workspace\n' >&2; exit 1; }
  pa2_v2_root="$(dirname -- "$pa2_v2_root")"
done
cd "$pa2_v2_root"
export PYTHONPATH="$pa2_v2_root/paper_training/.deps:$(dirname -- "$pa2_v2_training_dir"):$pa2_v2_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 "$pa2_v2_training_dir/v2/train.py" "$@"
