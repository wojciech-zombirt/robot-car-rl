#!/usr/bin/env bash
# Usage: ./train.sh [run-name]   then press Play in Unity when it says "Start training by pressing the Play button"
set -e
cd "$(dirname "$0")"
source venv/bin/activate
mlagents-learn config/chase_ball.yaml --run-id="${1:-run1}" --force
