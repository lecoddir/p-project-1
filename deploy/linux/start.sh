#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../backend"
bash ../deploy/linux/preflight.sh
exec ../.venv/bin/python -B -m release_service --proxy-socket "${LTM_SOCKET:?}" --data-directory "${DATA_DIR:?}"
