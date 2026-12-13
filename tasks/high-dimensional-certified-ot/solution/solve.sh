#!/usr/bin/env bash
set -euo pipefail
SOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cp "$SOL_DIR/solution.py" "${EAB_SOLUTION_PATH:-/app/solution.py}"
