#!/usr/bin/env bash
# One-time: create the Python 3.10 env with the ML-Agents trainer.
set -e
cd "$(dirname "$0")"
export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"
if command -v uv >/dev/null; then
  uv venv --python 3.10 venv
  source venv/bin/activate
  # grpcio 1.48.2 (pinned by mlagents) has no Apple-silicon wheel; override with a newer one.
  uv pip install --override overrides.txt mlagents==1.1.0
else
  echo "Need uv:  brew install uv"; exit 1
fi
echo "Done."
