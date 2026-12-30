# AI 超清与图片拆分工作台 Pro v4（AI SuperRes Studio）

一款纯 PyTorch 实现、零 `basicsr` 依赖的跨平台桌面端 AI 图像/视频超分辨率与高精度图片等分拆分工作台。支持 **图片 4K/8K/12K AI 超分**、**视频 2K/4K/8K 流式 AI 超分**（零硬盘临时帧缓存）以及 **像素级同尺寸图片等分拆分**。

---

## 核心功能

### 1. AI 图片超分（4K / 8K / 12K）
- **多格式支持**：支持 `PNG`、`JPG`、`JPEG`、`WEBP`、`BMP`、`TIF`、`TIFF`，并支持批量导入文件夹。
- **灵活分辨率规格**：内置 `2K (2560px)`、`4K (3840px)`、`8K (7680px)`、`12K (12288px)`、`原生 AI 单轮放大 (x4 / x2)` 以及自定义目标长边像素（自动多轮超分并结合 Lanczos 精确对齐）。
- **无损细节与通道保留**：支持超过 89MP 超大图像（`MAX_IMAGE_PIXELS = None`），自动校正 EXIF 方向，完整保留 PNG/WEBP 透明（Alpha）通道。
- **后处理与对比预览**：提供可调节的微细节锐化（UnsharpMask）；内置交互式左右拖动分屏对比画布，支持 **1:1 原像素缩放与拖拽平移** 查看细节。
- **工作流联动**：超分完成后可一键将结果图送入「图片等分拆分」标签页继续切图。
- **多种导出格式**：支持 `PNG (无损/透明)`、`JPG (95%高质量)`、`WEBP (95%高画质)`。

### 2. AI 视频流式超分（2K / 4K / 8K）
- **多格式支持**：支持 `MP4`、`MOV`、`MKV`、`AVI`、`WEBM`、`FLV`、`M4V`、`TS`、`WMV`。
- **零临时文件流式架构**：基于 `imageio-ffmpeg` / FFmpeg 管道逐帧解码与编码，无需将整段视频拆解为硬盘临时图片帧，极大节省磁盘空间。
- **硬件编码自动加速**：自动探测并优先调用 NVIDIA NVENC 硬件编码器（`h264_nvenc` / `hevc_nvenc`）；自动匹配策略下 4K 及以下优先使用 H.264，超过 4K 自动切换 H.265 (HEVC)，若环境不支持则自动回退至 `libx264` / `libx265` 软件编码。
- **音轨与画质控制**：默认无损拷贝/AAC 转码保留原声音轨，提供「极致画质 / 高画质推荐 / 省空间模式」三档编码质量。
- **实时监控**：处理过程中实时显示当前帧数、完成百分比、处理帧率（FPS）、预计剩余时间（ETA）并周期性刷新原画面与超清画面对比预览。

### 3. 内置 5 款官方 Real-ESRGAN 模型预设

| 模型预设名称 | 权重文件名 | 网络架构 | 原生倍率 | 大小 | 推荐场景 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 极速动漫/AI视频专用 (AnimeVideo v3) | `realesr-animevideov3.pth` | `SRVGGNetCompact` (16 conv) | 4x | ~3 MB | 动漫、AI 生成视频（极快首选） |
| 极速通用/实拍视频增强 (General x4v3) | `realesr-general-x4v3.pth` | `SRVGGNetCompact` (32 conv) | 4x | ~5 MB | 实拍视频、通用场景（快速推荐） |
| 写实照片 / 极致细节 (RealESRGAN x4plus) | `RealESRGAN_x4plus.pth` | `RRDBNet` (23 blocks) | 4x | ~64 MB | 摄影作品、人像、写实风景 |
| 动漫 / 插画 / 二次元精细 (Anime 6B) | `RealESRGAN_x4plus_anime_6B.pth` | `RRDBNet` (6 blocks) | 4x | ~17 MB | 二次元插画、线稿、漫画超分 |
| 自然轻度超分 / 保留原生质感 (x2plus) | `RealESRGAN_x2plus.pth` | `RRDBNet` (23 blocks) | 2x | ~64 MB | 轻度放大、保留原生颗粒与质感 |

> **说明**：出于仓库体积控制考虑，本仓库**不包含** `.pth` 模型权重文件。首次选择对应模型处理时，程序会自动从官方源下载权重至 `weights/` 目录，下载一次即可永久离线使用；也可点击界面右上角「**导入本地模型(.pth)**」手动导入。

### 4. 硬件加速与显存优化
- **跨平台设备自动探测**：支持 **NVIDIA CUDA**（兼容 RTX 50 / 40 / 30 / 20 系与 CUDA 12.8）、**Apple Silicon MPS** 以及 **CPU 安全/兼容模式**，支持界面内一键切换「自动优先 GPU 加速 / 强制 CPU 兼容模式」。
- **FP16 半精度推理**：CUDA 环境下默认开启 FP16 半精度加速，显著提升吞吐速度并降低显存占用。
- **Tile 分块与 OOM 自动降级**：提供「整帧极速（不分块） / 512px / 384px / 256px / 128px」五档策略；遇到显存不足（Out of Memory）时自动将分块尺寸减半（最低至 64px）并无缝继续推理。

### 5. 图片等分拆分（像素级同尺寸切割）
- **双拆分模式**：
  - **按行列均分**：内置 `2×2 四宫格`、`3×3 九宫格`、`4×4 十六宫格`、`1×2`、`2×1`、`1×3`、`3×1`、`2×3`、`3×2` 等快捷预设，支持最高 `50×50` 自定义行列数。
  - **按固定像素尺寸切块**：按指定宽高像素（如 `1024×1024`）精准切分。
- **3 种同尺寸对齐策略**（保证每张输出小图像素大小 100% 完全一致）：
  - 居中无损裁切余边（推荐，零变形）
  - 微调缩放对齐（保留 100% 完整画面）
  - 边缘纯色 / 透明补齐（保留全图不拉伸）
- **所见即所得预览与批量输出**：左侧画布实时叠加蓝色切割网格线与分块序号；支持批量文件夹处理、为每张原图自动创建独立子文件夹、连续编号（`_01`）或行列坐标（`_r01_c01`）命名，保留透明通道，支持 PNG / JPG / WEBP 导出。

---

## 项目目录结构

```text
AI-SuperRes-Studio/
├── core/
│   ├── __init__.py                 # 包初始化文件
│   ├── app.py                      # Tkinter 深色主题桌面主界面（超分 + 拆分双标签页）
│   ├── engine.py                   # 纯 PyTorch 超分推理引擎（RRDBNet / SRVGGNetCompact）
│   ├── video_engine.py             # FFmpeg 流式视频解码/编码与 NVENC 自动探测引擎
│   └── splitter.py                 # 同尺寸图片等分规划与批量导出模块
├── 双击启动_Windows.bat             # Windows 一键环境初始化与启动脚本
├── 双击启动_Mac.command             # macOS 一键环境初始化与启动脚本
├── 一键修复RTX50显卡报错_Windows.bat # RTX 50 系显卡 CUDA 12.8 一键修复脚本
├── 一键打包成EXE_Windows.bat        # 使用 PyInstaller 打包独立 EXE 脚本
├── 使用说明.txt                     # 随包附带的简明使用说明
├── .gitignore
└── README.md
```

运行时会在本地自动生成以下目录/文件（均已写入 `.gitignore`，不会提交到 Git）：
- `.venv/`：独立 Python 虚拟环境（含 PyTorch 等依赖，约 4GB）。
- `weights/`：自动下载或手动导入的 `.pth` 模型权重文件及临时 `.tmp` 文件。
- `upscaled/`：默认的 AI 超分输出目录。
- `split_output/`：默认的同尺寸图片拆分输出目录。
- `dist/`、`build/`：PyInstaller 打包生成的输出目录。
- `crash_log.txt`：程序启动异常时自动生成的崩溃日志。

---

## 快速开始

> **建议**：Windows 用户建议将项目放在非系统盘（如 `D:\AI_SuperRes_Pro_v4`），避免占用 C 盘空间。

### 方式一：Windows 一键启动（推荐）
1. 克隆或下载本项目到本地文件夹。
2. 双击运行 **`双击启动_Windows.bat`**（若系统弹出安全提示，选择「更多信息」→「仍要运行」）。
3. 首次启动会自动执行以下步骤（约 2～5 分钟，全程使用 `--no-cache-dir` 不留 C 盘 pip 缓存）：
   - 自动检测 Python 3.12 / 3.11 / 3.10（未安装时尝试通过 `winget` 安装 Python 3.11）；
   - 创建独立 `.venv` 虚拟环境；
   - 自动识别 NVIDIA 显卡并安装适配的 CUDA 12.8 PyTorch（若需兼容回退则自动尝试 Nightly CUDA 12.8 / CUDA 12.4，无独显则安装通用版）；
   - 安装 `pillow`、`numpy` 与轻量级视频组件 `imageio-ffmpeg`；
   - 自检通过后自动打开 GUI 主界面。
4. 从第二次开始双击即可秒开。

### 方式二：macOS 一键启动
1. 确保系统已安装 `python3`。
2. 在终端赋予执行权限并运行（或直接双击）：
   ```bash
   chmod +x 双击启动_Mac.command
   ./双击启动_Mac.command
   ```

### 方式三：手动安装与运行
```bash
# 1. 创建并激活虚拟环境
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. 安装核心依赖（NVIDIA GPU 示例：CUDA 12.8）
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
# 若无 NVIDIA 独显，可改用：
# pip install --no-cache-dir torch

pip install --no-cache-dir pillow numpy imageio-ffmpeg

# 3. 启动桌面应用
python core/app.py
```

---

## 打包为独立 EXE（Windows）

在已完成一次初始化（存在 `.venv`）的前提下，直接双击运行 **`一键打包成EXE_Windows.bat`**，脚本会自动安装 `pyinstaller` 并将程序打包为单目录可执行文件，生成到：

```text
dist\AI_SuperRes_Pro_v4\AI_SuperRes_Pro_v4.exe
```

---

## 常见问题（FAQ）

**1. RTX 50 系列显卡提示 CUDA 内核不兼容（`no kernel image`）怎么办？**
- 关闭软件后，双击根目录的 **`一键修复RTX50显卡报错_Windows.bat`**，脚本会自动卸载旧版 PyTorch 并重装支持 RTX 50 系的 CUDA 12.8（必要时尝试 Nightly 预览版）并执行卷积算子自检。
- 若驱动暂未更新，也可先在界面右侧「运算设备」下拉框切换为「**强制 CPU 兼容模式**」应急使用。

**2. 首次运行自动下载模型失败怎么办？**
- 可通过以下官方地址手动下载对应的 `.pth` 权重文件，再点击界面右上角「**导入本地模型(.pth)**」或直接放入 `weights/` 目录：
  - `realesr-animevideov3.pth`：<https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth>
  - `realesr-general-x4v3.pth`：<https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth>
  - `RealESRGAN_x4plus.pth`：<https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth>
  - `RealESRGAN_x4plus_anime_6B.pth`：<https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth>
  - `RealESRGAN_x2plus.pth`：<https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth>

**3. 处理高分辨率图片/视频时显存不足（OOM）？**
- 引擎已内置 OOM 自动降级机制（会自动将 Tile 减半重试）；若希望更加稳定，也可以主动将右侧「显存分块策略 (Tile)」调小为 `384px`、`256px` 或 `128px`。

**4. 视频超分速度较慢或文件过大？**
- 视频超分建议优先选用前两款基于 `SRVGGNetCompact` 的极速模型（`AnimeVideo v3` 或 `General x4v3`），并将目标规格设为 `2K` 或 `4K`（12K 视频逐帧推理耗时极长）；
- 若显存 ≥ 12GB，可将 Tile 策略选为「整帧极速 (不分块)」以获得最高吞吐。

**5. 会占用 C 盘空间吗？**
- 所有启动脚本均已设置 `PIP_NO_CACHE_DIR=1` 并以 `--no-cache-dir` 安装依赖，且视频超分采用全内存流式管道，不产生临时帧缓存文件。建议将整个项目目录与输出目录放置在 D 盘或其他大容量磁盘中。

---

## 致谢

- 本项目的网络结构（`RRDBNet` / `SRVGGNetCompact`）与预训练模型权重来源：[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
