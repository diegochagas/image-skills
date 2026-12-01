#!/usr/bin/env bash
# finish-pages setup (also run by <repo>/setup.sh): installs ./node_modules
# (ag-psd + canvas, for psd_finish.mjs). Python deps (opencv, numpy) come from
# the shared <repo>/venv. The text measuring is manga-translator-ptbr's
# text_metrics.mjs, so that skill's node_modules must exist too.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v npm >/dev/null 2>&1; then
    echo "ERROR: npm not found - finish-pages needs node + ag-psd." >&2
    exit 1
fi
npm install --silent
echo "node_modules ready: ag-psd $(node -p "require('./node_modules/ag-psd/package.json').version")"
