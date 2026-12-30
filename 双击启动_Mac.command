#!/bin/bash
cd "$(dirname "$0")"
export PIP_NO_CACHE_DIR=1
if ! command -v python3 &> /dev/null; then
    echo "[提示] 未检测到 python3，请先安装 Python 3"
    exit 1
fi
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/python -c "import torch, PIL, numpy, imageio_ffmpeg" 2>/dev/null || {
    .venv/bin/python -m pip install --no-cache-dir --upgrade pip
    .venv/bin/pip install --no-cache-dir torch pillow numpy imageio-ffmpeg -i https://pypi.tuna.tsinghua.edu.cn/simple || .venv/bin/pip install --no-cache-dir torch pillow numpy imageio-ffmpeg
}
.venv/bin/python core/app.py
