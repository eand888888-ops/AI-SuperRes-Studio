@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PIP_NO_CACHE_DIR=1"
title Fix RTX 50 CUDA 12.8

if not exist ".venv\Scripts\python.exe" goto :NO_VENV

echo [1/3] 正在卸载旧版 PyTorch...
".venv\Scripts\pip.exe" uninstall -y torch torchvision torchaudio

echo [2/3] 正在安装支持 RTX 50 系的 CUDA 12.8 引擎...
".venv\Scripts\pip.exe" install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128

echo [3/3] 正在执行显卡卷积算子自检...
".venv\Scripts\python.exe" -c "import torch,torch.nn as nn; assert torch.cuda.is_available(); x=torch.zeros(1,3,16,16,device='cuda'); nn.Conv2d(3,3,3,padding=1).cuda()(x); torch.cuda.synchronize(); print('自检 100% 通过！显卡:', torch.cuda.get_device_name(0))"
if not errorlevel 1 goto :DONE

echo 正式版未通过，正在尝试 CUDA 12.8 预览版...
".venv\Scripts\pip.exe" uninstall -y torch
".venv\Scripts\pip.exe" install --no-cache-dir --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
".venv\Scripts\python.exe" -c "import torch,torch.nn as nn; assert torch.cuda.is_available(); x=torch.zeros(1,3,16,16,device='cuda'); nn.Conv2d(3,3,3,padding=1).cuda()(x); torch.cuda.synchronize(); print('预览版自检通过！显卡:', torch.cuda.get_device_name(0))"
if errorlevel 1 goto :FAIL

:DONE
echo 修复完成！请关闭本窗口后双击「双击启动_Windows.bat」。
pause
exit /b 0

:NO_VENV
echo 请先双击运行一次「双击启动_Windows.bat」完成初始化！
pause
exit /b 1

:FAIL
echo 显卡自检仍未通过，请确认 NVIDIA 驱动已更新到最新版本后重试，或拍照发我。
pause
exit /b 1
