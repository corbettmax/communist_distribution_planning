#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON="${PYTHON:-python}"
GRID_STEP="${GRID_STEP:-0.25}"
TICKS="${TICKS:-100}"
WORKERS="${WORKERS:-1}"
SEEDS="${SEEDS:-0}"
INVESTMENTS="${INVESTMENTS:-0.60}"
NASH_TOLERANCE="${NASH_TOLERANCE:-0}"
ALLOCATION_POLICY="${ALLOCATION_POLICY:-joint}"
NOISY="${NOISY:-0}"
RESUME="${RESUME:-0}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
OUTPUT_DIR="${OUTPUT_DIR:-output/results/equilibrium/run-$RUN_ID}"

cd "$PROJECT_ROOT"
args=(
  --grid-step "$GRID_STEP"
  --ticks "$TICKS"
  --workers "$WORKERS"
  --seeds "$SEEDS"
  --investments "$INVESTMENTS"
  --nash-tolerance "$NASH_TOLERANCE"
  --allocation-policy "$ALLOCATION_POLICY"
  --output-dir "$OUTPUT_DIR"
)

if [[ -n "${STRATEGIES:-}" ]]; then
  args+=(--strategies "$STRATEGIES")
fi

case "$NOISY" in
  0) ;;
  1) args+=(--noisy) ;;
  *) echo "NOISY must be 0 or 1" >&2; exit 2 ;;
esac

case "$RESUME" in
  0) ;;
  1) args+=(--resume) ;;
  *) echo "RESUME must be 0 or 1" >&2; exit 2 ;;
esac

"$PYTHON" -m experiments.equilibrium_experiments "${args[@]}"
