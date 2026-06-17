#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
exec /home/orangepi/dx-all-suite/dx-runtime/venv-dx-runtime/bin/python \
  src/main.py \
  --fixed-strength 0.38 \
  --allow-score-drop \
  --preset balanced \
  "$@"
