#!/bin/bash
set -eu
cd "$(dirname "$0")"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
exec .venv/bin/python "$@"
