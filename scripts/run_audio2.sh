#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2"
cd "$ROOT_DIR"

if [[ ! -d ".venv_audio2" ]]; then
  echo "Missing .venv_audio2 in $ROOT_DIR"
  exit 1
fi

source .venv_audio2/bin/activate

python -m pip install -U certifi >/dev/null 2>&1 || true
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"

exec python -m Audio2.models.main Audio2/models/config.yaml
