#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
torch_build="${1:-cu118}"
case "$torch_build" in
  cpu|cu118) ;;
  *) echo 'Usage: bash setup.sh [cu118|cpu]' >&2; exit 2 ;;
esac
"${PYTHON_BIN:-python3}" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13), "Use Python 3.11, 3.12 or 3.13"'
"${PYTHON_BIN:-python3}" -m venv "$bundle_dir/.venv"
python_bin="$bundle_dir/.venv/bin/python"
"$python_bin" -m pip install --upgrade pip
"$python_bin" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url "https://download.pytorch.org/whl/$torch_build"
"$python_bin" -m pip install -r "$bundle_dir/requirements.txt"
echo 'Environment ready. Run bash run.sh --help for usage.'
