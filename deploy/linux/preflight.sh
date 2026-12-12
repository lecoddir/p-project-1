#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../backend"
test "$(id -u)" != 0
test "$(uname -sm)" = 'Linux x86_64'
test -s ../frontend/dist/index.html
test ! -w release_service/policy.py
../.venv/bin/python -B ../deploy/linux/preflight.py
