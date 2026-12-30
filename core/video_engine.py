from __future__ import annotations
import io
import platform
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

from core.engine import AIUpscalerEngine, calc_target_size


def _no_window_kwargs() -> dict:
    if platform.system() == "Windows":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"startupinfo": si, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def find_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass

    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff

    raise RuntimeError(
        "未检测到视频解码引擎 FFmpeg！\n\n"
        "请关闭软件后双击一次「双击启动_Windows.bat」，程序会自动安装轻量级的 imageio-ffmpeg 组件。"
    )


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    total_frames: int
    has_audio: bool
    preview_frame: Optional[Image.Image] = None


def parse_ffmpeg_metadata(stderr_text: str) -> Tuple[float, float, bool]:
    duration = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m_dur:
        h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        duration = h * 3600 + m * 60 + s

    fps = 30.0
    video_lines = [line for line in stderr_text.splitlines() if "Video:" in line]
    search_target = video_lines[0] if video_lines else stderr_text
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", search_target)
    if m_fps:
        val = float(m_fps.group(1))
        if 1.0 <= val <= 240.0:
            fps = val
    else:
        m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", search_target)
        if m_tbr:
            val = float(m_tbr.group(1))
            if 1.0 <= val <= 240.0:
                fps = val

    has_audio = "Audio:" in stderr_text
    return fps, duration, has_audio


def probe_video(video_path: Path) -> VideoInfo:
    ffmpeg = find_ffmpeg_exe()

    meta_proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_no_window_kwargs(),
    )
    stderr_text = meta_proc.stderr.decode("utf-8", errors="replace")
    fps, duration, has_audio = parse_ffmpeg_metadata(stderr_text)

    frame_proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_no_window_kwargs(),
    )
    if frame_proc.returncode != 0 or not frame_proc.stdout:
        raise RuntimeError(
            f"无法解析视频画面：{video_path.name}\n{frame_proc.stderr.decode('utf-8', errors='replace')[:300]}"
        )

    preview = Image.open(io.BytesIO(frame_proc.stdout)).convert("RGB")
    w, h = preview.size
    total_frames = max(1, int(round(duration * fps))) if duration > 0 else 0

    return VideoInfo(
        width=w,
        height=h,
        fps=fps,
        duration=duration,
        total_frames=total_frames,
        has_audio=has_audio,
        preview_frame=preview,
    )


def _probe_encoder_works(ffmpeg: str, encoder: str, width: int, height: int) -> bool:
    if encoder == "h264_nvenc" and (width > 4096 or height > 4096):
        return False
    if encoder == "hevc_nvenc" and (width > 8192 or height > 8192):
        return False

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=10",
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=8, **_no_window_kwargs()
        )
        return res.returncode == 0
    except Exception:
        return False


def select_video_encoder(
    ffmpeg: str,
    codec_pref: str,
    target_w: int,
    target_h: int,
    quality_level: str,
    prefer_nvenc: bool = True,
) -> Tuple[str, list[str], str]:
    is_gt_4k = max(target_w, target_h) > 4096
    use_hevc = codec_pref.startswith("H.265") or (codec_pref.startswith("自动") and is_gt_4k)

    if quality_level.startswith("极致画质"):
        crf_264, crf_265, cq_nv = "15", "17", "16"
    elif quality_level.startswith("高画质"):
        crf_264, crf_265, cq_nv = "18", "20", "19"
    else:
        crf_264, crf_265, cq_nv = "22", "24", "23"

    if use_hevc:
        if prefer_nvenc and _probe_encoder_works(ffmpeg, "hevc_nvenc", target_w, target_h):
            return (
                "hevc_nvenc",
                ["-preset", "p5", "-rc", "vbr", "-cq", cq_nv, "-b:v", "0", "-tag:v", "hvc1"],
                "H.265 (NVIDIA GPU 硬件编码)",
            )
        return (
            "libx265",
            ["-preset", "medium", "-crf", crf_265, "-tag:v", "hvc1"],
            "H.265 (CPU 软件编码)",
        )
    else:
        if prefer_nvenc and _probe_encoder_works(ffmpeg, "h264_nvenc", target_w, target_h):
            return (
                "h264_nvenc",
                ["-preset", "p5", "-rc", "vbr", "-cq", cq_nv, "-b:v", "0"],
                "H.264 (NVIDIA GPU 硬件编码)",
            )
        return (
            "libx264",
            ["-preset", "medium", "-crf", crf_264],
            "H.264 (CPU 软件编码)",
        )


def format_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--:--"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def upscale_video_streaming(
    engine: AIUpscalerEngine,
    src_path: Path,
    out_path: Path,
    target_long_edge: Optional[int],
    tile_size: int = 512,
    sharpen_strength: float = 0.0,
    codec_pref: str = "自动匹配 (4K用H.264 / 8K用H.265)",
    quality_level: str = "高画质推荐 (平衡体积与清晰度)",
    keep_audio: bool = True,
    cancel_event: Optional[threading.Event] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    preview_cb: Optional[Callable[[Image.Image, Image.Image], None]] = None,
) -> Tuple[int, int, int]:
    ffmpeg = find_ffmpeg_exe()
    info = probe_video(src_path)

    target_w, target_h = calc_target_size(
        info.width, info.height, target_long_edge, engine.current_scale, even_dims=True
    )

    codec_name, codec_args, codec_label = select_video_encoder(
        ffmpeg=ffmpeg,
        codec_pref=codec_pref,
        target_w=target_w,
        target_h=target_h,
        quality_level=quality_level,
        prefer_nvenc=(engine.device.type == "cuda"),
    )

    if log_cb:
        dur_txt = f"{info.duration:.1f}秒" if info.duration > 0 else "未知时长"
        log_cb(
            f"视频信息：{info.width}×{info.height} → {target_w}×{target_h} | "
            f"{info.fps:.2f} FPS | {dur_txt} (约 {info.total_frames} 帧) | 编码：{codec_label}"
        )

    temp_out = out_path.with_name(f".tmp_{out_path.name}")
    if temp_out.exists():
        try:
            temp_out.unlink()
        except OSError:
            pass

    dec_cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    enc_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{info.fps:.6f}",
        "-i",
        "-",
    ]

    if keep_audio and info.has_audio:
        enc_cmd.extend(["-i", str(src_path), "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        enc_cmd.extend(["-map", "0:v:0", "-an"])

    enc_cmd.extend(["-c:v", codec_name, *codec_args, "-pix_fmt", "yuv420p"])

    if keep_audio and info.has_audio:
        if src_path.suffix.lower() in {".mp4", ".mov", ".m4v"}:
            enc_cmd.extend(["-c:a", "copy"])
        else:
            enc_cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        enc_cmd.extend(["-shortest"])

    enc_cmd.extend(["-movflags", "+faststart", str(temp_out)])

    frame_bytes = info.width * info.height * 3
    dec_proc = subprocess.Popen(
        dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window_kwargs()
    )
    enc_proc = subprocess.Popen(
        enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window_kwargs()
    )

    assert dec_proc.stdout is not None and enc_proc.stdin is not None
    frames_done = 0
    t_start = time.time()
    last_preview_t = 0.0

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("用户已中止视频超分")

            raw = dec_proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break

            frame_np = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3))

            out_np = engine.upscale_rgb_np(
                rgb_np=frame_np,
                target_long_edge=target_long_edge,
                tile_size=tile_size,
                sharpen_strength=sharpen_strength,
                even_dims=True,
                cancel_event=cancel_event,
                status_cb=None,
                progress_cb=None,
                clear_cuda_cache=False,
            )

            try:
                enc_proc.stdin.write(np.ascontiguousarray(out_np).tobytes())
            except BrokenPipeError:
                err_msg = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
                raise RuntimeError(f"视频编码器写入中断：{err_msg[:400]}")

            frames_done += 1
            now = time.time()
            elapsed = max(0.001, now - t_start)
            fps_speed = frames_done / elapsed

            if info.total_frames > 0:
                pct = min(99.5, frames_done * 100.0 / info.total_frames)
                rem_frames = max(0, info.total_frames - frames_done)
                eta_str = format_eta(rem_frames / max(0.01, fps_speed))
                if progress_cb:
                    progress_cb(pct)
                if status_cb:
                    status_cb(
                        f"视频超分中：第 {frames_done}/{info.total_frames} 帧 ({pct:.1f}%) · "
                        f"{fps_speed:.2f} 帧/秒 · 预计剩余 {eta_str}"
                    )
            else:
                if status_cb:
                    status_cb(f"视频超分中：已处理 {frames_done} 帧 · {fps_speed:.2f} 帧/秒")

            if preview_cb and (frames_done == 1 or (now - last_preview_t) >= 2.5):
                last_preview_t = now
                preview_cb(
                    Image.fromarray(frame_np, mode="RGB"),
                    Image.fromarray(out_np, mode="RGB"),
                )

        if status_cb:
            status_cb("正在封装最终 MP4 视频与音轨...")

        enc_proc.stdin.close()
        dec_proc.stdout.close()

        dec_proc.wait()
        enc_rc = enc_proc.wait()

        if enc_rc != 0:
            err_msg = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
            raise RuntimeError(f"视频封装失败 (code {enc_rc})：{err_msg[:400]}")

        if frames_done == 0:
            err_msg = dec_proc.stderr.read().decode("utf-8", errors="replace") if dec_proc.stderr else ""
            raise RuntimeError(f"未能从视频中读取到有效画面：{err_msg[:400]}")

        temp_out.replace(out_path)

        if engine.device.type == "cuda":
            import torch
            torch.cuda.empty_cache()

        return target_w, target_h, frames_done

    except Exception:
        for proc in (dec_proc, enc_proc):
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
        if temp_out.exists():
            try:
                temp_out.unlink()
            except OSError:
                pass
        raise
