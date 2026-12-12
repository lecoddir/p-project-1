#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(id -u)" != 0
test "$(uname -sm)" = 'Linux x86_64'
python3.12 -c 'import sys; assert sys.version_info[:2]==(3,12)'
test -r frontend/dist/index.html
# Run as the deployment owner before making the release read-only to the service.
# An offline, operator-reviewed Linux wheelhouse is required.
: "${WHEELHOUSE:?path to verified Linux wheels}"
test -d "$WHEELHOUSE"
if [[ ! -e .venv ]]; then python3.12 -m venv .venv; fi
.venv/bin/python -m pip --isolated install --no-index --only-binary=:all: --find-links "$WHEELHOUSE" --require-hashes -r deploy/linux/linux-wheels.lock
.venv/bin/python -m pip check
(cd backend && ../.venv/bin/python -B -c 'from release_service.policy import verify_bytes; verify_bytes()')
