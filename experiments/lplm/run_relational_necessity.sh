#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results/relational_necessity
.venv/bin/python -m unittest discover -s relational_necessity -p 'test_*.py' -v > results/relational_necessity/tests.txt 2>&1 || { cat results/relational_necessity/tests.txt; exit 1; }
cat results/relational_necessity/tests.txt
exec .venv/bin/python -m relational_necessity.run "$@"
