#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python}"

cd "$PROJECT_ROOT"
"$PYTHON" -m unittest discover \
  --start-directory tests \
  --pattern 'test_*.py' \
  --verbose
