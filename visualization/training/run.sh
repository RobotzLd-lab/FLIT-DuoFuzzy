#!/usr/bin/env bash
set -euo pipefail
pa2_training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
pa2_root="$pa2_training_dir"
while [[ ! -d "$pa2_root/ompl/pdt" || ! -d "$pa2_root/ddpg_training" ]]; do
  [[ "$pa2_root" != / ]] || { printf 'Cannot locate ws_fuzzy workspace\n' >&2; exit 1; }
  pa2_root="$(dirname -- "$pa2_root")"
done
cd "$pa2_root"
export PYTHONPATH="$pa2_root/paper_training/.deps:$(dirname -- "$pa2_training_dir"):$pa2_root${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python3 "$pa2_training_dir/train.py" "$@"
