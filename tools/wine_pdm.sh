#!/usr/bin/env bash
# Thin wrapper; all path and environment logic lives in the Python entry point.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$root/tools/wine_pdm.py" "$@"
