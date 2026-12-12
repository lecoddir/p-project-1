#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../backend"
exec ../.venv/bin/python -B -m release_service.maintenance backup "${DATA_DIR:?}" "${1:?new backup directory}"
