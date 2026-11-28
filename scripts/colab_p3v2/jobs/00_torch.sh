#!/usr/bin/env bash
# v1 서버 Isaac 파이썬과 같은 torch 2.10.0+cu128로 맞춘다(설치본 기본 2.7.0+cu126은 Blackwell sm_120 미지원).
set -euo pipefail
source /content/w/env.sh
uv pip install -q --python $PY "torch==2.10.0" --index-url https://download.pytorch.org/whl/cu128
$PY -c "import torch; x=torch.randn(256,512,device='cuda'); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), float((x@x.T).sum()))"
VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json XDG_RUNTIME_DIR=/tmp vulkaninfo --summary 2>&1 | grep -a -i "deviceName\|driverVersion\|apiVersion\|ERROR\|incompatible" | head -10
echo JOB00_OK
