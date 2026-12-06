#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/home/robot/cs577/cs50700-robot-learning
SIM_ENV=/home/robot/cs577/environment/isaacsim
SIM_SETUP="${ISAAC_SIM_SETUP:-/home/robot/cs577/environment/isaacsim-setup}"
if [ -n "${ISAAC_SHARD_HOME:-}" ]; then
  export HOME="$ISAAC_SHARD_HOME"
fi
export VIRTUAL_ENV="$SIM_ENV"
export PATH="$SIM_ENV/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/sim${PYTHONPATH:+:$PYTHONPATH}"
export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
export OMNI_KIT_ACCEPT_EULA=YES
export XDG_CACHE_HOME="$SIM_SETUP/cache"
export XDG_CONFIG_HOME="$SIM_SETUP/config"
export XDG_DATA_HOME="$SIM_SETUP/data"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
cd "$PROJECT_ROOT"
exec "$SIM_ENV/bin/python" "$@"
