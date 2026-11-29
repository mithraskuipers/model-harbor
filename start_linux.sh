#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    python3 -m venv --clear .venv
fi

if ! .venv/bin/python -c 'import flask, requests' >/dev/null 2>&1; then
    echo "Setting up Model Harbor dependencies..."
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python app.py
