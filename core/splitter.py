from __future__ import annotations
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


# Edge-alignment policies that GUARANTEE every output tile has 100% identical (W, H)
ALIGN_MODES = {
    "居中无损裁切余边（推荐 · 零变形且大小100%一致）": "crop",
    "微调缩放对齐（保留100%完整画面 · 大小100%一致）": "resize",
    "边缘纯色/透明补齐（保留全图不拉伸 · 大小100%一致）": "pad",
}

GRID_PRESETS = {
    "2×2 四宫格 (4张)": (2, 2),
    "3×3 九宫格 (9张)": (3, 3),
    "4×4 十六宫格 (16张)": (4, 4),
    "1×2 左右均分 (2张)": (1, 2),
    "2×1 上下均分 (2张)": (2, 1),
    "1×3 横向三连 (3张)": (1, 3),
    "3×1 竖向三连 (3张)": (3, 1),
    "2×3 六宫格 (6张)": (2, 3),
    "3×2 六宫格 (6张)": (3, 2),
    "自定义行列数": None,
}


@dataclass
class SplitPlan:
    rows: int
    cols: int
    tile_w: int
    tile_h: int
    total_tiles: int
    work_w: int
    work_h: int
    crop_offset_x: int
    crop_offset_y: int
    align_mode: str


def compute_split_plan(
    img_w: int,
    img_h: int,
    mode: str,  # "grid" or "pixel"
    rows: int = 3,
    cols: int = 3,
    fixed_w: int = 512,
    fixed_h: int = 512,
    align_mode: str = "crop",
) -> SplitPlan:
    """
    Calculate an exact splitting plan where EVERY single output tile
    is strictly (tile_w, tile_h) in pixel dimensions.
    """
    if mode == "pixel":
        tw = max(16, int(fixed_w))
        th = max(16, int(fixed_h))
        if align_mode == "pad":
            c = max(1, math.ceil(img_w / tw))
            r = max(1, math.ceil(img_h / th))
        elif align_mode == "resize":
            c = max(1, round(img_w / tw))
            r = max(1, round(img_h / th))
        else:  # crop
            c = max(1, img_w // tw)
            r = max(1, img_h // th)
            if img_w < tw:
                tw = img_w
            if img_h < th:
                th = img_h
        work_w = c * tw
        work_h = r * th
    else:
        r = max(1, min(50, int(rows)))
        c = max(1, min(50, int(cols)))
        if align_mode == "pad":
            tw = max(1, math.ceil(img_w / c))
            th = max(1, math.ceil(img_h / r))
        elif align_mode == "resize":
            tw = max(1, round(img_w / c))
            th = max(1, round(img_h / r))
        else:  # crop
            tw = max(1, img_w // c)
            th = max(1, img_h // r)
        work_w = c * tw
        work_h = r * th

    crop_offset_x = max(0, (img_w - work_w) // 2) if align_mode == "crop" else 0
    crop_offset_y = max(0, (img_h - work_h) // 2) if align_mode == "crop" else 0

    return SplitPlan(
        rows=r,
        cols=c,
        tile_w=tw,
        tile_h=th,
        total_tiles=r * c,
        work_w=work_w,
        work_h=work_h,
        crop_offset_x=crop_offset_x,
        crop_offset_y=crop_offset_y,
        align_mode=align_mode,
    )


def prepare_canvas_for_split(
    img: Image.Image,
    plan: SplitPlan,
    pad_color: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Normalize image to exact (work_w, work_h) so every cropped tile has identical size."""
    img = ImageOps.exif_transpose(img)
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    work = img.convert("RGBA") if has_alpha else img.convert("RGB")
    w, h = work.size

    if w == plan.work_w and h == plan.work_h:
        return work

    if plan.align_mode == "resize":
        return work.resize((plan.work_w, plan.work_h), LANCZOS)

    if plan.align_mode == "pad":
        if has_alpha:
            canvas = Image.new("RGBA", (plan.work_w, plan.work_h), pad_color)
        else:
            canvas = Image.new("RGB", (plan.work_w, plan.work_h), pad_color[:3])
        paste_x = max(0, (plan.work_w - w) // 2)
        paste_y = max(0, (plan.work_h - h) // 2)
        # If image somehow exceeds canvas on one axis, crop centered first
        if w > plan.work_w or h > plan.work_h:
            cx0 = max(0, (w - plan.work_w) // 2)
            cy0 = max(0, (h - plan.work_h) // 2)
            work = work.crop((cx0, cy0, cx0 + min(w, plan.work_w), cy0 + min(h, plan.work_h)))
        canvas.paste(work, (paste_x, paste_y))
        return canvas

    # Default: "crop" centered without distortion
    x0 = max(0, (w - plan.work_w) // 2)
    y0 = max(0, (h - plan.work_h) // 2)
    return work.crop((x0, y0, x0 + plan.work_w, y0 + plan.work_h))


def split_image_to_files(
    img: Image.Image,
    out_dir: Path,
    base_name: str,
    plan: SplitPlan,
    fmt_choice: str = "PNG (无损/透明)",
    naming_style: str = "seq",  # "seq" -> _01, _02 | "rc" -> _r01_c01
    pad_color: Tuple[int, int, int, int] = (255, 255, 255, 0),
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    work = prepare_canvas_for_split(img, plan, pad_color=pad_color)

    ext, pil_fmt, save_kwargs = ".png", "PNG", {"compress_level": 6}
    if fmt_choice.startswith("JPG"):
        ext, pil_fmt, save_kwargs = ".jpg", "JPEG", {"quality": 95, "subsampling": 0}
    elif fmt_choice.startswith("WEBP"):
        ext, pil_fmt, save_kwargs = ".webp", "WEBP", {"quality": 95}

    saved_paths: List[Path] = []
    digits = max(2, len(str(plan.total_tiles)))
    idx = 0

    for r in range(plan.rows):
        for c in range(plan.cols):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("用户已中止拆分")

            idx += 1
            x0 = c * plan.tile_w
            y0 = r * plan.tile_h
            tile = work.crop((x0, y0, x0 + plan.tile_w, y0 + plan.tile_h))

            if pil_fmt == "JPEG" and tile.mode != "RGB":
                if tile.mode == "RGBA":
                    bg = Image.new("RGB", tile.size, (255, 255, 255))
                    bg.paste(tile, mask=tile.split()[3])
                    tile = bg
                else:
                    tile = tile.convert("RGB")

            if naming_style == "rc":
                fname = f"{base_name}_r{r+1:02d}_c{c+1:02d}{ext}"
            else:
                fname = f"{base_name}_{idx:0{digits}d}{ext}"

            out_path = out_dir / fname
            tile.save(out_path, format=pil_fmt, **save_kwargs)
            saved_paths.append(out_path)

            if progress_cb:
                progress_cb(idx, plan.total_tiles)

    return saved_paths
