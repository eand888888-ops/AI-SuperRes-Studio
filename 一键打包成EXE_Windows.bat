@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PIP_NO_CACHE_DIR=1"
title Build Standalone EXE

if not exist ".venv\Scripts\python.exe" goto :NO_VENV

".venv\Scripts\pip.exe" install --no-cache-dir pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
".venv\Scripts\pyinstaller.exe" --noconfirm --noconsole --onedir --name "AI_SuperRes_Pro_v4" --add-data "core;core" "core\app.py"

if exist "dist\AI_SuperRes_Pro_v4\AI_SuperRes_Pro_v4.exe" goto :OK
echo [失败] 打包出错，请查看上方日志。
pause
exit /b 1

:OK
echo [成功] 独立 EXE 软件已生成到 dist\AI_SuperRes_Pro_v4\ 目录！
explorer "dist\AI_SuperRes_Pro_v4"
pause
exit /b 0

:NO_VENV
echo 请先双击运行一次「双击启动_Windows.bat」完成初始化！
pause
exit /b 1
