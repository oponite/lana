#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd)
BUILD_DIR=${LANA_BUILD_DIR:-"$ROOT_DIR/build"}

case ${1:---tiny} in
    --tiny|--final) ;;
    *) echo "usage: $0 --tiny|--final" >&2; exit 2 ;;
esac

exec python3 "$ROOT_DIR/experiments/ghost_paradigm/run_gates.py" "$1" --build-dir "$BUILD_DIR"
