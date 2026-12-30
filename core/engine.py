from __future__ import annotations
import math
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow 8K / 12K / 16K ultra-high-resolution images (>89MP)
Image.MAX_IMAGE_PIXELS = None
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


# ==============================================================================
# 1. Neural Network Architectures (Pure PyTorch, Zero basicsr dependency)
# ==============================================================================
def pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    b, c, hh, hw = x.size()
    out_channel = c * (scale ** 2)
    h = hh // scale
    w = hw // scale
    x_view = x.view(b, c, h, scale, w, scale)
    return x_view.permute(0, 1, 3, 5, 2, 4).reshape(b, out_channel, h, w)


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x, scale=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(
            self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        feat = self.lrelu(
            self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class SRVGGNetCompact(nn.Module):
    """Official Real-ESRGAN v3 Compact Architecture (5x~10x faster, ideal for Video)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_conv: int = 16,
        upscale: int = 4,
        act_type: str = "prelu",
    ):
        super().__init__()
        self.num_in_ch = num_in_ch
        self.num_out_ch = num_out_ch
        self.num_feat = num_feat
        self.num_conv = num_conv
        self.upscale = upscale
        self.act_type = act_type

        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(self._make_act(act_type, num_feat))

        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(self._make_act(act_type, num_feat))

        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    @staticmethod
    def _make_act(act_type: str, num_feat: int) -> nn.Module:
        if act_type == "relu":
            return nn.ReLU(inplace=True)
        if act_type == "prelu":
            return nn.PReLU(num_parameters=num_feat)
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


# ==============================================================================
# 2. Model Presets & Resolution Planner
# ==============================================================================
MODEL_CONFIGS = {
    "极速动漫/AI视频专用 (AnimeVideo v3 · 极快推荐)": {
        "filename": "realesr-animevideov3.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        ],
        "arch": "srvgg",
        "num_conv": 16,
        "scale": 4,
        "size_mb": 3,
    },
    "极速通用/实拍视频增强 (General x4v3 · 快速推荐)": {
        "filename": "realesr-general-x4v3.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        ],
        "arch": "srvgg",
        "num_conv": 32,
        "scale": 4,
        "size_mb": 5,
    },
    "写实照片 / 极致细节 (RealESRGAN x4plus)": {
        "filename": "RealESRGAN_x4plus.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            "https://huggingface.co/lllyasviel/Annotators/resolve/main/RealESRGAN_x4plus.pth",
        ],
        "arch": "rrdb",
        "num_block": 23,
        "scale": 4,
        "size_mb": 64,
    },
    "动漫 / 插画 / 二次元精细 (RealESRGAN Anime 6B)": {
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
            "https://huggingface.co/lllyasviel/Annotators/resolve/main/RealESRGAN_x4plus_anime_6B.pth",
        ],
        "arch": "rrdb",
        "num_block": 6,
        "scale": 4,
        "size_mb": 17,
    },
    "自然轻度超分 / 保留原生质感 (RealESRGAN x2plus)": {
        "filename": "RealESRGAN_x2plus.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        ],
        "arch": "rrdb",
        "num_block": 23,
        "scale": 2,
        "size_mb": 64,
    },
}

RESOLUTION_PRESETS = {
    "2K 高清 (长边 2560px · 视频推荐)": 2560,
    "4K 超清 (长边 3840px · 图片/视频首选)": 3840,
    "8K 极清 (长边 7680px)": 7680,
    "12K 巨幅 (长边 12288px · 仅建议图片)": 12288,
    "原生 AI 单轮放大 (x4 / x2)": None,
    "自定义目标长边像素": -1,
}

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".m4v", ".ts", ".wmv"}
SUPPORTED_EXTS = SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_VIDEO_EXTS


def make_even(n: int) -> int:
    return max(2, n - (n % 2))


def detect_device() -> Tuple[torch.device, str, Optional[str]]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        cap_str = f"sm_{cap[0]}{cap[1]}"
        try:
            x = torch.zeros((1, 3, 8, 8), device="cuda", dtype=torch.float32)
            conv = nn.Conv2d(3, 3, 3, padding=1).to("cuda")
            with torch.no_grad():
                _ = conv(x)
            torch.cuda.synchronize()
            del x, conv
            torch.cuda.empty_cache()
            return (
                torch.device("cuda"),
                f"NVIDIA GPU: {gpu_name} ({cap_str} · CUDA {torch.version.cuda})",
                None,
            )
        except Exception as e:
            warn = (
                f"检测到显卡 {gpu_name} ({cap_str}) 与当前 PyTorch (CUDA {torch.version.cuda}) "
                f"内核不兼容。\n请关闭软件后双击「一键修复RTX50显卡报错_Windows.bat」升级至 CUDA 12.8！\n"
                f"当前已自动回退到 CPU 安全模式。\n详情：{e}"
            )
            return torch.device("cpu"), f"CPU 安全模式（{gpu_name} 待修复）", warn

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Silicon GPU (MPS)", None
    return torch.device("cpu"), "CPU 模式（无独显加速）", None


def calc_target_size(
    orig_w: int,
    orig_h: int,
    target_long_edge: Optional[int],
    model_scale: int = 4,
    even_dims: bool = False,
) -> Tuple[int, int]:
    if target_long_edge is None:
        tw, th = orig_w * model_scale, orig_h * model_scale
    elif orig_w >= orig_h:
        tw = target_long_edge
        th = max(1, round(orig_h * target_long_edge / orig_w))
    else:
        th = target_long_edge
        tw = max(1, round(orig_w * target_long_edge / orig_h))

    if even_dims:
        tw = make_even(tw)
        th = make_even(th)
    return tw, th


# ==============================================================================
# 3. AI Super-Resolution Engine (Tiled + Whole-Frame Fast Path + Auto-OOM)
# ==============================================================================
class AIUpscalerEngine:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.best_device, self.device_label, self.cuda_warning = detect_device()
        self.device = self.best_device
        self.use_half = self.device.type == "cuda"
        self.current_model_key: Optional[str] = None
        self.current_scale: int = 4
        self.model: Optional[nn.Module] = None

    def set_compute_mode(self, force_cpu: bool):
        target = torch.device("cpu") if force_cpu else self.best_device
        if target != self.device:
            self.device = target
            if self.device.type != "cuda":
                self.use_half = False
            if self.model is not None:
                self.model = self.model.float().to(self.device)
                if self.use_half:
                    self.model = self.model.half()

    def set_half_precision(self, enabled: bool):
        new_half = bool(enabled) and (self.device.type == "cuda")
        if new_half != self.use_half:
            self.use_half = new_half
            if self.model is not None:
                self.model = self.model.half() if self.use_half else self.model.float()

    def ensure_model(
        self,
        model_key: str,
        status_cb: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ):
        if self.current_model_key == model_key and self.model is not None:
            return

        cfg = MODEL_CONFIGS[model_key]
        model_path = self.weights_dir / cfg["filename"]

        if not model_path.exists():
            temp_path = model_path.with_suffix(".tmp")
            last_err = None
            for idx, url in enumerate(cfg["urls"], start=1):
                if status_cb:
                    status_cb(
                        f"首次使用，正在下载 AI 模型 {cfg['filename']} (~{cfg['size_mb']}MB，线路 {idx}/{len(cfg['urls'])})..."
                    )
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "Mozilla/5.0 AI-SuperRes-Studio"}
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        total = int(resp.headers.get("Content-Length", 0))
                        downloaded = 0
                        chunk_size = 1024 * 128
                        with open(temp_path, "wb") as f:
                            while True:
                                chunk = resp.read(chunk_size)
                                if not chunk:
                                    break
                                f.write(chunk)
                                downloaded += len(chunk)
                                if total > 0 and progress_cb:
                                    progress_cb(min(100.0, downloaded * 100.0 / total))
                    temp_path.replace(model_path)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if temp_path.exists():
                        try:
                            temp_path.unlink()
                        except OSError:
                            pass

            if last_err is not None or not model_path.exists():
                raise RuntimeError(
                    f"AI 模型自动下载失败：{last_err}\n\n"
                    f"你可以手动下载权重文件，然后点击右上角「导入本地模型(.pth)」：\n"
                    f"模型文件名：{cfg['filename']}\n"
                    f"保存目录：{self.weights_dir}\n"
                    f"下载地址：{cfg['urls'][0]}"
                )

        if status_cb:
            mode_txt = self.device_label if self.device.type != "cpu" else "CPU 模式"
            status_cb(f"正在将 AI 模型加载到 {mode_txt} ...")

        if cfg["arch"] == "srvgg":
            model: nn.Module = SRVGGNetCompact(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_conv=cfg["num_conv"],
                upscale=cfg["scale"],
                act_type="prelu",
            )
        else:
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                scale=cfg["scale"],
                num_feat=64,
                num_block=cfg["num_block"],
                num_grow_ch=32,
            )

        try:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(model_path, map_location="cpu")

        if "params_ema" in ckpt:
            state_dict = ckpt["params_ema"]
        elif "params" in ckpt:
            state_dict = ckpt["params"]
        else:
            state_dict = ckpt

        model.load_state_dict(state_dict, strict=True)
        model.eval().to(self.device)
        if self.use_half:
            model.half()

        self.model = model
        self.current_model_key = model_key
        self.current_scale = cfg["scale"]

    def _infer_single_pass_np(
        self,
        img_np: np.ndarray,
        tile_size: int = 512,
        tile_pad: int = 16,
        cancel_event: Optional[threading.Event] = None,
        tile_progress_cb: Optional[Callable[[int, int], None]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        assert self.model is not None
        scale = self.current_scale
        h, w, _ = img_np.shape

        cur_tile = 0 if tile_size <= 0 else max(64, tile_size)

        while True:
            try:
                if cur_tile == 0 or (w <= cur_tile and h <= cur_tile):
                    return self._execute_whole_frame(img_np, scale, tile_progress_cb)
                return self._execute_tiled(
                    img_np, cur_tile, tile_pad, scale, cancel_event, tile_progress_cb
                )
            except RuntimeError as e:
                err_low = str(e).lower()
                if "no kernel image" in err_low:
                    raise RuntimeError(
                        "显卡 CUDA 内核版本不兼容（常见于 RTX 50 系列显卡使用了旧版 CUDA 12.4 引擎）。\n\n"
                        "解决办法：\n"
                        "1. 关闭本软件，双击文件夹里的「一键修复RTX50显卡报错_Windows.bat」；\n"
                        "2. 或在右侧「运算设备」切换为「强制 CPU 兼容模式」。"
                    ) from e
                if "out of memory" in err_low:
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    next_tile = 512 if cur_tile == 0 else cur_tile // 2
                    if next_tile >= 64:
                        cur_tile = next_tile
                        if status_cb:
                            status_cb(f"检测到显存吃紧，自动切换分块 {cur_tile}px 并继续...")
                        continue
                raise

    def _execute_whole_frame(
        self,
        img_np: np.ndarray,
        scale: int,
        tile_progress_cb: Optional[Callable[[int, int], None]],
    ) -> np.ndarray:
        h, w, _ = img_np.shape
        mod_pad_h = (2 - h % 2) % 2 if scale == 2 else 0
        mod_pad_w = (2 - w % 2) % 2 if scale == 2 else 0
        work = (
            np.pad(img_np, ((0, mod_pad_h), (0, mod_pad_w), (0, 0)), mode="reflect")
            if (mod_pad_h or mod_pad_w)
            else img_np
        )

        with torch.no_grad():
            tensor = (
                torch.from_numpy(np.ascontiguousarray(work))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .div_(255.0)
                .to(self.device)
            )
            if self.use_half:
                tensor = tensor.half()
            pred = self.model(tensor)
            pred = pred.float().clamp_(0.0, 1.0).mul_(255.0).round_()
            out_np = pred.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()

        if tile_progress_cb:
            tile_progress_cb(1, 1)
        return out_np[: h * scale, : w * scale, :]

    def _execute_tiled(
        self,
        img_np: np.ndarray,
        tile_size: int,
        tile_pad: int,
        scale: int,
        cancel_event: Optional[threading.Event],
        tile_progress_cb: Optional[Callable[[int, int], None]],
    ) -> np.ndarray:
        h, w, _ = img_np.shape
        mod_pad_h = (2 - h % 2) % 2 if scale == 2 else 0
        mod_pad_w = (2 - w % 2) % 2 if scale == 2 else 0
        work = (
            np.pad(img_np, ((0, mod_pad_h), (0, mod_pad_w), (0, 0)), mode="reflect")
            if (mod_pad_h or mod_pad_w)
            else img_np
        )
        ph, pw, _ = work.shape

        out_np = np.zeros((ph * scale, pw * scale, 3), dtype=np.uint8)
        tiles_x = math.ceil(pw / tile_size)
        tiles_y = math.ceil(ph / tile_size)
        total_tiles = tiles_x * tiles_y
        done_tiles = 0

        with torch.no_grad():
            for y in range(tiles_y):
                for x in range(tiles_x):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("用户已取消任务")

                    in_x0 = x * tile_size
                    in_x1 = min(in_x0 + tile_size, pw)
                    in_y0 = y * tile_size
                    in_y1 = min(in_y0 + tile_size, ph)

                    in_x0_pad = max(in_x0 - tile_pad, 0)
                    in_x1_pad = min(in_x1 + tile_pad, pw)
                    in_y0_pad = max(in_y0 - tile_pad, 0)
                    in_y1_pad = min(in_y1 + tile_pad, ph)

                    if scale == 2:
                        if (in_x1_pad - in_x0_pad) % 2 != 0:
                            if in_x1_pad < pw:
                                in_x1_pad += 1
                            elif in_x0_pad > 0:
                                in_x0_pad -= 1
                        if (in_y1_pad - in_y0_pad) % 2 != 0:
                            if in_y1_pad < ph:
                                in_y1_pad += 1
                            elif in_y0_pad > 0:
                                in_y0_pad -= 1

                    patch = work[in_y0_pad:in_y1_pad, in_x0_pad:in_x1_pad, :]
                    tensor = (
                        torch.from_numpy(np.ascontiguousarray(patch))
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .float()
                        .div_(255.0)
                        .to(self.device)
                    )
                    if self.use_half:
                        tensor = tensor.half()

                    pred = self.model(tensor)
                    pred = pred.float().clamp_(0.0, 1.0).mul_(255.0).round_()
                    pred_np = pred.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()

                    out_x0 = in_x0 * scale
                    out_x1 = in_x1 * scale
                    out_y0 = in_y0 * scale
                    out_y1 = in_y1 * scale

                    t_x0 = (in_x0 - in_x0_pad) * scale
                    t_x1 = (in_x1 - in_x0_pad) * scale
                    t_y0 = (in_y0 - in_y0_pad) * scale
                    t_y1 = (in_y1 - in_y0_pad) * scale

                    out_np[out_y0:out_y1, out_x0:out_x1, :] = pred_np[t_y0:t_y1, t_x0:t_x1, :]

                    done_tiles += 1
                    if tile_progress_cb:
                        tile_progress_cb(done_tiles, total_tiles)

        return out_np[: h * scale, : w * scale, :]

    def upscale_rgb_np(
        self,
        rgb_np: np.ndarray,
        target_long_edge: Optional[int],
        tile_size: int = 512,
        sharpen_strength: float = 0.0,
        even_dims: bool = False,
        cancel_event: Optional[threading.Event] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
        clear_cuda_cache: bool = True,
    ) -> np.ndarray:
        orig_h, orig_w, _ = rgb_np.shape
        orig_long = max(orig_w, orig_h)
        scale = self.current_scale

        if target_long_edge is None:
            target_w, target_h = calc_target_size(orig_w, orig_h, None, scale, even_dims=even_dims)
            if status_cb:
                status_cb(f"AI {scale}x 超分推理中 ({orig_w}×{orig_h} → {target_w}×{target_h})...")
            out_np = self._infer_single_pass_np(
                rgb_np,
                tile_size=tile_size,
                cancel_event=cancel_event,
                tile_progress_cb=lambda d, t: progress_cb(d * 100.0 / t) if progress_cb else None,
                status_cb=status_cb,
            )
            if out_np.shape[1] != target_w or out_np.shape[0] != target_h:
                out_np = np.array(
                    Image.fromarray(out_np, mode="RGB").resize((target_w, target_h), LANCZOS),
                    dtype=np.uint8,
                )
        else:
            target_w, target_h = calc_target_size(
                orig_w, orig_h, target_long_edge, scale, even_dims=even_dims
            )
            if orig_long >= target_long_edge:
                if status_cb:
                    status_cb(f"原画面 ({orig_w}×{orig_h}) 已达目标规格，执行 Lanczos 精确缩放...")
                out_np = np.array(
                    Image.fromarray(rgb_np, mode="RGB").resize((target_w, target_h), LANCZOS),
                    dtype=np.uint8,
                )
                if progress_cb:
                    progress_cb(100.0)
            else:
                needed_ratio = target_long_edge / orig_long
                total_passes = max(1, math.ceil(math.log(needed_ratio, scale)))
                cur_np = rgb_np

                for p in range(total_passes):
                    cur_h, cur_w, _ = cur_np.shape
                    cur_long = max(cur_w, cur_h)

                    if p > 0 and cur_long * scale > target_long_edge:
                        pre_long = max(orig_long, math.ceil(target_long_edge / scale))
                        if pre_long < cur_long:
                            pre_w = max(1, round(cur_w * pre_long / cur_long))
                            pre_h = max(1, round(cur_h * pre_long / cur_long))
                            cur_np = np.array(
                                Image.fromarray(cur_np, mode="RGB").resize((pre_w, pre_h), LANCZOS),
                                dtype=np.uint8,
                            )
                            cur_h, cur_w, _ = cur_np.shape

                    if status_cb:
                        status_cb(
                            f"第 {p+1}/{total_passes} 轮 AI 超分 ({cur_w}×{cur_h} → {cur_w*scale}×{cur_h*scale})..."
                        )

                    def _pass_prog(done, total, pass_idx=p):
                        if progress_cb:
                            base = pass_idx * 100.0 / total_passes
                            span = 100.0 / total_passes
                            progress_cb(base + span * (done / total))

                    cur_np = self._infer_single_pass_np(
                        cur_np,
                        tile_size=tile_size,
                        cancel_event=cancel_event,
                        tile_progress_cb=_pass_prog,
                        status_cb=status_cb,
                    )

                if cur_np.shape[1] != target_w or cur_np.shape[0] != target_h:
                    if status_cb:
                        status_cb(f"正在精细对齐至目标尺寸 {target_w}×{target_h} ...")
                    cur_np = np.array(
                        Image.fromarray(cur_np, mode="RGB").resize((target_w, target_h), LANCZOS),
                        dtype=np.uint8,
                    )
                out_np = cur_np

        if sharpen_strength > 0.04:
            pct = int(round(sharpen_strength * 100))
            pil_tmp = Image.fromarray(out_np, mode="RGB").filter(
                ImageFilter.UnsharpMask(radius=1.2, percent=pct, threshold=3)
            )
            out_np = np.array(pil_tmp, dtype=np.uint8)

        if clear_cuda_cache and self.device.type == "cuda":
            torch.cuda.empty_cache()

        return out_np

    def upscale_image(
        self,
        img: Image.Image,
        target_long_edge: Optional[int],
        tile_size: int = 256,
        sharpen_strength: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> Image.Image:
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        rgba = img.convert("RGBA") if has_alpha else None
        rgb = rgba.convert("RGB") if has_alpha else img.convert("RGB")
        rgb_np = np.array(rgb, dtype=np.uint8)

        out_np = self.upscale_rgb_np(
            rgb_np=rgb_np,
            target_long_edge=target_long_edge,
            tile_size=tile_size,
            sharpen_strength=sharpen_strength,
            even_dims=False,
            cancel_event=cancel_event,
            status_cb=status_cb,
            progress_cb=progress_cb,
            clear_cuda_cache=True,
        )
        out_rgb = Image.fromarray(out_np, mode="RGB")

        if has_alpha and rgba is not None:
            alpha = rgba.split()[3].resize(out_rgb.size, LANCZOS)
            out_rgba = out_rgb.convert("RGBA")
            out_rgba.putalpha(alpha)
            return out_rgba
        return out_rgb
