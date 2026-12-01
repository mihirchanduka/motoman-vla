#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${XAUTHORITY:-}" ]; then
  XAUTHORITY="$(ls -t /run/user/"$(id -u)"/xauth_* 2>/dev/null | head -1 || true)"
  export XAUTHORITY
fi
exec nix-shell --run "MUJOCO_GL=glfw PYOPENGL_PLATFORM= python -u scripts/stack_view.py $*"
