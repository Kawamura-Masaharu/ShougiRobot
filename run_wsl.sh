#!/usr/bin/env bash
# 入力の検査と物理実験に失敗しても、直前の正常な out/ は残す。
set -euo pipefail
cd "$(dirname "$0")"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then
    echo '先に bash setup_wsl.sh を実行する。' >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
movie=1
gl=disable
if [[ -z "${SHOGI_FONT:-}" && -f /mnt/c/Windows/Fonts/meiryo.ttc ]]; then export SHOGI_FONT=/mnt/c/Windows/Fonts/meiryo.ttc; fi
args=()
while (($#)); do
    case "$1" in
      --help|-h)
          echo 'bash run_wsl.sh [--full] [--no-video] [以下のオプション。出力先は out/ 固定]'
          MUJOCO_GL=disable "$py" robot.py --help
          exit 0 ;;
      --list-examples)
          MUJOCO_GL=disable "$py" robot.py --list-examples
          exit 0 ;;
      --camera) gl=egl; export LIBGL_ALWAYS_SOFTWARE=1 PYOPENGL_PLATFORM=egl; args+=("$1") ;;
      --no-video) movie=0 ;;
      --full) args+=(--trials 30) ;;
      --king-2a|--fill-hands|--tsume|--tsume-extended) args+=("$1") ;;
      --bias-mm|--sfen|--sfen-file|--example|--seed|--trials|--jitter-mm|--tilt-deg|--first|--reply|--final)
          if (($#<2)); then echo "$1 の値が必要" >&2; exit 2; fi
          args+=("$1" "$2")
          shift ;;
      *) echo "不明な引数 $1。bash run_wsl.sh --help で確認する。" >&2; exit 2 ;;
    esac
    shift
done
mkdir -p runs
pending=$(mktemp -d runs/pending-XXXXXXXX)
if ! MUJOCO_GL="$gl" "$py" robot.py "${args[@]}" --out "$pending"; then
    if ! rmdir "$pending" 2>/dev/null; then echo "失敗した記録は $pending に残した。" >&2; fi
    exit 1
fi
if ! MUJOCO_GL=disable "$py" verify.py --out "$pending"; then
    echo "検証に失敗した記録は $pending に残した。" >&2
    exit 1
fi
if [[ -e out || -L out ]]; then
    previous=$(mktemp -d runs/run-XXXXXXXX)
    mv out "$previous/out"
    echo "前回の出力を $previous/out に保存した。"
fi
mv "$pending" out
if [[ -f out/summary.csv ]]; then cat out/summary.csv; fi
if (( ! movie )); then exit 0; fi
for item in ffmpeg ffprobe; do
  command -v "$item" >/dev/null || { echo "Missing $item. Install ffmpeg." >&2; exit 1; }
done
if [[ -z "${SHOGI_FONT:-}" && ! -f /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc ]]; then
  echo '日本語フォントが必要。fonts-noto-cjk を導入するか SHOGI_FONT にフルパスを指定。' >&2
  exit 1
fi
if ! LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$py" preview.py; then
    echo 'EGL を利用できなかったため OSMesa で再試行。' >&2
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa "$py" preview.py
fi
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames,duration -of default=noprint_wrappers=1 out/ShogiRobot_preview.mp4
echo '完了。動画は out/ShogiRobot_preview.mp4 に保存した。'
