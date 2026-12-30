@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PIP_NO_CACHE_DIR=1"

title AI SuperRes Pro v4 Launcher
echo ====================================================================
echo   AI 超清与图片拆分工作台 Pro v4 完整修复版
echo   支持 4K/8K/12K 图片超分 + 2K/4K/8K 视频超分 + 同尺寸图片拆分
echo   提示：建议解压到 D 盘运行，避免占用 C 盘空间
echo ====================================================================
echo.

REM 0. Check core files exist
if exist "core\core\app.py" goto :FIX_NESTED_CORE
goto :CHECK_CORE

:FIX_NESTED_CORE
echo [自动整理] 检测到嵌套的 core 文件夹，正在修复目录结构...
xcopy /e /y /q "core\core\*" "core\" >nul
rmdir /s /q "core\core" >nul 2>&1

:CHECK_CORE
if not exist "core\app.py" goto :ERR_NO_CORE
if not exist "core\video_engine.py" goto :ERR_NO_CORE
if not exist "core\splitter.py" goto :ERR_NO_CORE

REM 1. Reuse existing .venv if already created
if exist ".venv\Scripts\python.exe" goto :CHECK_DEPS

REM 2. Find best compatible Python version (prefer 3.12 / 3.11 / 3.10 for PyTorch CUDA 12.8)
set "PY_CMD="
where py >nul 2>&1
if errorlevel 1 goto :TRY_PYTHON

py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.12"
if defined PY_CMD goto :CREATE_VENV

py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.11"
if defined PY_CMD goto :CREATE_VENV

py -3.10 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.10"
if defined PY_CMD goto :CREATE_VENV

py -3 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :CREATE_VENV

:TRY_PYTHON
where python >nul 2>&1
if errorlevel 1 goto :INSTALL_PYTHON
python --version >nul 2>&1
if errorlevel 1 goto :INSTALL_PYTHON
set "PY_CMD=python"
goto :CREATE_VENV

:INSTALL_PYTHON
echo [提示] 未检测到 Python 运行环境，正在尝试通过 Windows 自动安装 Python 3.11...
where winget >nul 2>&1
if errorlevel 1 goto :ERR_NO_PYTHON
winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
echo.
echo Python 3.11 安装流程已结束，请关闭本窗口后重新双击「双击启动_Windows.bat」。
pause
exit /b 0

:CREATE_VENV
echo [1/4] 首次启动，正在使用 %PY_CMD% 创建独立运行环境 .venv ...
%PY_CMD% -m venv .venv
if errorlevel 1 goto :ERR_VENV

:CHECK_DEPS
echo [2/4] 正在检查 AI 显卡加速引擎...
".venv\Scripts\python.exe" -c "import torch, PIL, numpy" >nul 2>&1
if not errorlevel 1 goto :CHECK_FFMPEG

echo 首次运行需要下载安装 PyTorch 显卡引擎，约 2 到 5 分钟，全程不留 C 盘缓存...
".venv\Scripts\python.exe" -m pip install --no-cache-dir --upgrade pip

nvidia-smi >nul 2>&1
if errorlevel 1 goto :INSTALL_CPU_TORCH

echo [显卡识别] 检测到 NVIDIA 显卡，正在安装 CUDA 12.8 加速引擎（支持 RTX 50/40/30/20 系）...
".venv\Scripts\pip.exe" install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
".venv\Scripts\python.exe" -c "import torch,torch.nn as nn; x=torch.zeros(1,3,8,8,device='cuda'); nn.Conv2d(3,3,3,padding=1).cuda()(x); torch.cuda.synchronize(); print('[自检通过] GPU:', torch.cuda.get_device_name(0))" 2>nul
if not errorlevel 1 goto :INSTALL_PIL_NP

echo [适配重试] 正在尝试 CUDA 12.8 预览版引擎...
".venv\Scripts\pip.exe" uninstall -y torch
".venv\Scripts\pip.exe" install --no-cache-dir --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
".venv\Scripts\python.exe" -c "import torch,torch.nn as nn; x=torch.zeros(1,3,8,8,device='cuda'); nn.Conv2d(3,3,3,padding=1).cuda()(x); torch.cuda.synchronize()" 2>nul
if not errorlevel 1 goto :INSTALL_PIL_NP

echo [适配重试] 正在回退 CUDA 12.4 兼容版引擎...
".venv\Scripts\pip.exe" uninstall -y torch
".venv\Scripts\pip.exe" install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124
goto :INSTALL_PIL_NP

:INSTALL_CPU_TORCH
echo [显卡识别] 未检测到 NVIDIA 独显，正在安装通用版 PyTorch...
".venv\Scripts\pip.exe" install --no-cache-dir torch -i https://pypi.tuna.tsinghua.edu.cn/simple

:INSTALL_PIL_NP
echo 正在安装图像处理基础库 Pillow 与 NumPy...
".venv\Scripts\pip.exe" install --no-cache-dir pillow numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 ".venv\Scripts\pip.exe" install --no-cache-dir pillow numpy
if errorlevel 1 goto :ERR_DEPS

:CHECK_FFMPEG
echo [3/4] 正在检查视频解码与封装引擎 imageio-ffmpeg ...
".venv\Scripts\python.exe" -c "import imageio_ffmpeg" >nul 2>&1
if not errorlevel 1 goto :PREFLIGHT

echo 正在安装轻量级视频引擎 imageio-ffmpeg（约 35MB，无 C 盘缓存）...
".venv\Scripts\pip.exe" install --no-cache-dir imageio-ffmpeg -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 ".venv\Scripts\pip.exe" install --no-cache-dir imageio-ffmpeg
if errorlevel 1 goto :ERR_FFMPEG

:PREFLIGHT
echo [4/4] 正在自检程序模块并打开软件界面...
".venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, '.'); import core.app"
if errorlevel 1 goto :ERR_APP

if exist ".venv\Scripts\pythonw.exe" goto :RUN_GUI
".venv\Scripts\python.exe" "core\app.py"
if errorlevel 1 goto :ERR_APP
exit /b 0

:RUN_GUI
start "" ".venv\Scripts\pythonw.exe" "core\app.py"
exit /b 0

:ERR_NO_CORE
echo.
echo [错误] 当前目录缺少 core 程序文件！
echo 请先右键压缩包选择「全部解压缩」到 D 盘普通文件夹，再双击启动，不要在压缩包预览界面直接点。
pause
exit /b 1

:ERR_NO_PYTHON
echo.
echo [错误] 未检测到 Python，请前往 https://www.python.org/downloads/ 下载安装 Python 3.11（勾选 Add Python to PATH）。
start https://www.python.org/downloads/
pause
exit /b 1

:ERR_VENV
echo.
echo [错误] 创建 .venv 运行环境失败，请检查磁盘剩余空间或文件夹权限。
pause
exit /b 1

:ERR_DEPS
echo.
echo [错误] 安装 PyTorch 或图像库失败，请检查网络连接后重新双击本文件。
pause
exit /b 1

:ERR_FFMPEG
echo.
echo [错误] 安装视频引擎 imageio-ffmpeg 失败，请检查网络连接后重新双击本文件。
pause
exit /b 1

:ERR_APP
echo.
echo [错误] 程序自检未通过，请直接把上方黑框里的文字拍照发给我即可定位修复！
pause
exit /b 1
