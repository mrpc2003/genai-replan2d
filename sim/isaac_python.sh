#!/usr/bin/env bash
# Isaac Sim 5.1 파이썬 실행기(서버 pro6000b 전용).
# 서버 OS는 Ubuntu 20.04(glibc 2.31)이고 Isaac Sim은 glibc 2.34 이상을 요구한다.
# 공용 simroot의 Ubuntu 24.04 로더·라이브러리와 호스트 NVIDIA 드라이버 라이브러리(nvlibs)로
# Isaac Sim의 kit python을 실행한다(simroot/py24.sh와 같은 방식). 캐시와 설정은 이 과제 폴더에만 쓴다.
set -eo pipefail
unset DISPLAY XAUTHORITY WAYLAND_DISPLAY
S=/workspace/mart_team2/isaac-sim
R=/workspace/mart_team2/simroot/rootfs
W=/workspace/mart_team2/genai-replan2d
export HOME="$W/home/isaac"
mkdir -p "$HOME"
export CARB_APP_PATH="$S/kit" ISAAC_PATH="$S" EXP_PATH="$S/apps" RESOURCE_NAME=IsaacSim
source "$S/setup_python_env.sh"
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d
export OMNI_KIT_ACCEPT_EULA=YES
exec "$R/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" \
  --preload "$S/kit/libcarb.so" \
  --library-path "$R/usr/lib/x86_64-linux-gnu:/workspace/mart_team2/simroot/nvlibs:${LD_LIBRARY_PATH:-}" \
  "$S/kit/python/bin/python3" "$@"
