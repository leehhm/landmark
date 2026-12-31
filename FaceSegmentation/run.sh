#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${FACESEG_PYTHON:-}" ]]; then
  python_bin="$FACESEG_PYTHON"
elif [[ -x "$bundle_dir/.venv/bin/python" ]]; then
  python_bin="$bundle_dir/.venv/bin/python"
else
  python_bin="python3"
fi
export MPLBACKEND=Agg
exec "$python_bin" "$bundle_dir/predict.py" "$@"
