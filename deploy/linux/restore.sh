#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../backend"
exec ../.venv/bin/python -B -m release_service.maintenance restore "${1:?new data directory}" "${2:?snapshot path}" --inventory-sha256 "${3:?trusted digest}"
