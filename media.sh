#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${SHOGI_FONT:-}" && -f /mnt/c/Windows/Fonts/meiryo.ttc ]]; then
  export SHOGI_FONT=/mnt/c/Windows/Fonts/meiryo.ttc
fi
bash experiment.sh validate.py
for name in unseen white retry; do
  bash experiment.sh preview.py --out "results_v3/$name"
done
bash experiment.sh report.py
bash experiment.sh film.py
.venv/bin/python package.py
