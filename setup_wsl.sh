#!/usr/bin/env bash
# WSL 2, Ubuntu 24.04 x86-64. Pass --apt explicitly to install OS packages.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  --apt)
    sudo apt-get update
    sudo apt-get install -y python3 python3-venv ffmpeg fonts-noto-cjk libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6
    ;;
  "") ;;
  *) echo 'Usage: bash setup_wsl.sh [--apt]' >&2; exit 2 ;;
esac
if ! command -v python3.12 >/dev/null; then
  echo 'Python 3.12 が見つからない。Ubuntu 24.04 の WSL 2 を推奨。' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  python3.12 -m venv .venv
fi
.venv/bin/python -c "import sys; print(sys.version); assert sys.version_info[:2] == (3,12), '.venv must use Python 3.12'"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
echo 'Python 環境を確認した。次は bash run_wsl.sh を実行。'
