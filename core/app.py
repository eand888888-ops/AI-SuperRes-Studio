from __future__ import annotations
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.engine import (
    AIUpscalerEngine,
    LANCZOS,
    MODEL_CONFIGS,
    RESOLUTION_PRESETS,
    SUPPORTED_EXTS,
    SUPPORTED_IMAGE_EXTS,
    SUPPORTED_VIDEO_EXTS,
    calc_target_size,
    is_video_file,
)
from core.video_engine import probe_video, upscale_video_streaming
from core.splitter import (
    ALIGN_MODES,
    GRID_PRESETS,
    SplitPlan,
    compute_split_plan,
    split_image_to_files,
)


def open_folder_in_explorer(folder: Path):
    folder = folder.resolve()
    system = platform.system()
    if system == "Windows":
        os.startfile(str(folder))
    elif system == "Darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


TILE_PRESETS = {
    "整帧极速 (不分块 · 12G+大显存视频推荐)": 0,
    "512px (RTX 40/50 独显推荐)": 512,
    "384px (8GB 显存均衡)": 384,
    "256px (6GB 显存安全)": 256,
    "128px (低显存防爆)": 128,
}


# ==============================================================================
# Widget 1: Interactive Split-Screen Before / After Comparison Canvas
# ==============================================================================
class CompareCanvas(tk.Canvas):
    def __init__(self, master, **kwargs):
        super().__init__(master, bg="#10131A", highlightthickness=0, **kwargs)
        self.before_pil: Image.Image | None = None
        self.after_pil: Image.Image | None = None
        self.split_ratio: float = 0.5
        self.zoom_100: bool = False
        self.pan_x: float = 0.5
        self.pan_y: float = 0.5
        self._dragging_split = False
        self._dragging_pan = False
        self._last_mouse = (0, 0)
        self._tk_img = None

        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set_before(self, img: Image.Image):
        self.before_pil = ImageOps.exif_transpose(img).convert("RGB")
        self.after_pil = None
        self.zoom_100 = False
        self.pan_x = 0.5
        self.pan_y = 0.5
        self.redraw()

    def set_pair(self, before_img: Image.Image, after_img: Image.Image):
        self.before_pil = before_img.convert("RGB")
        self.after_pil = after_img.convert("RGB")
        self.redraw()

    def set_after(self, img: Image.Image):
        self.after_pil = img.convert("RGB")
        self.split_ratio = 0.5
        self.redraw()

    def clear(self):
        self.before_pil = None
        self.after_pil = None
        self._tk_img = None
        self.delete("all")
        self.redraw()

    def set_zoom_mode(self, zoom_100: bool):
        self.zoom_100 = zoom_100
        self.redraw()

    def _on_press(self, event):
        if self.after_pil is None:
            return
        cw = max(1, self.winfo_width())
        divider_x = int(cw * self.split_ratio)
        if abs(event.x - divider_x) <= 22 or not self.zoom_100:
            self._dragging_split = True
            self.split_ratio = max(0.02, min(0.98, event.x / cw))
            self.redraw()
        else:
            self._dragging_pan = True
            self._last_mouse = (event.x, event.y)

    def _on_drag(self, event):
        if self._dragging_split and self.after_pil is not None:
            cw = max(1, self.winfo_width())
            self.split_ratio = max(0.02, min(0.98, event.x / cw))
            self.redraw()
        elif self._dragging_pan and self.zoom_100 and self.after_pil is not None:
            dx = event.x - self._last_mouse[0]
            dy = event.y - self._last_mouse[1]
            self._last_mouse = (event.x, event.y)
            aw, ah = self.after_pil.size
            self.pan_x = max(0.0, min(1.0, self.pan_x - dx / max(1, aw)))
            self.pan_y = max(0.0, min(1.0, self.pan_y - dy / max(1, ah)))
            self.redraw()

    def _on_release(self, _event):
        self._dragging_split = False
        self._dragging_pan = False

    def redraw(self):
        self.delete("all")
        cw = max(10, self.winfo_width())
        ch = max(10, self.winfo_height())

        if self.before_pil is None:
            self.create_text(
                cw // 2,
                ch // 2,
                text="点击上方「🖼 选择图片」「🎬 选择视频」或「📁 批量文件夹」\n\n图片支持：4K / 8K / 12K（PNG / JPG / WEBP / BMP / TIFF）\n视频支持：2K / 4K / 8K（MP4 / MOV / MKV / AVI / WEBM · 零临时缓存）\n\n处理完成后可左右拖动中线实时对比，也可一键送去「✂️ 图片等分拆分」",
                fill="#7D8799",
                font=("Microsoft YaHei UI", 10),
                justify="center",
            )
            return

        if self.after_pil is None:
            disp = self._fit_image(self.before_pil, cw - 20, ch - 20)
            self._tk_img = ImageTk.PhotoImage(disp)
            self.create_image(cw // 2, ch // 2, image=self._tk_img, anchor="center")
            return

        if not self.zoom_100:
            after_disp = self._fit_image(self.after_pil, cw - 20, ch - 20)
            dw, dh = after_disp.size
            before_disp = self.before_pil.resize((dw, dh), LANCZOS)
        else:
            aw, ah = self.after_pil.size
            bw, bh = self.before_pil.size
            dw = min(cw - 16, aw)
            dh = min(ch - 16, ah)
            cx = int(self.pan_x * max(0, aw - dw))
            cy = int(self.pan_y * max(0, ah - dh))
            after_disp = self.after_pil.crop((cx, cy, cx + dw, cy + dh))

            rx0 = cx * bw / aw
            ry0 = cy * bh / ah
            rx1 = (cx + dw) * bw / aw
            ry1 = (cy + dh) * bh / ah
            before_crop = self.before_pil.crop(
                (int(rx0), int(ry0), max(int(rx0) + 1, int(rx1)), max(int(ry0) + 1, int(ry1)))
            )
            before_disp = before_crop.resize((dw, dh), LANCZOS)

        img_x0 = (cw - dw) // 2
        img_y0 = (ch - dh) // 2
        divider_x = int(cw * self.split_ratio)
        split_px = max(0, min(dw, divider_x - img_x0))

        comp = after_disp.copy()
        if split_px > 0:
            left_slice = before_disp.crop((0, 0, split_px, dh))
            comp.paste(left_slice, (0, 0))

        self._tk_img = ImageTk.PhotoImage(comp)
        self.create_image(img_x0, img_y0, image=self._tk_img, anchor="nw")

        line_x = img_x0 + split_px
        self.create_line(line_x, img_y0, line_x, img_y0 + dh, fill="#3B82F6", width=2)
        cy = img_y0 + dh // 2
        self.create_oval(line_x - 14, cy - 14, line_x + 14, cy + 14, fill="#3B82F6", outline="#FFFFFF", width=2)
        self.create_text(line_x, cy, text="◀▶", fill="#FFFFFF", font=("Microsoft YaHei UI", 8, "bold"))

        self.create_rectangle(img_x0 + 10, img_y0 + 10, img_x0 + 72, img_y0 + 34, fill="#111827", outline="#374151")
        self.create_text(img_x0 + 41, img_y0 + 22, text="原画面", fill="#D1D5DB", font=("Microsoft YaHei UI", 9, "bold"))

        self.create_rectangle(img_x0 + dw - 102, img_y0 + 10, img_x0 + dw - 10, img_y0 + 34, fill="#1D4ED8", outline="#60A5FA")
        self.create_text(img_x0 + dw - 56, img_y0 + 22, text="AI 超清结果", fill="#FFFFFF", font=("Microsoft YaHei UI", 9, "bold"))

    @staticmethod
    def _fit_image(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
        max_w = max(50, max_w)
        max_h = max(50, max_h)
        w, h = img.size
        ratio = min(max_w / w, max_h / h)
        nw = max(1, int(w * ratio))
        nh = max(1, int(h * ratio))
        return img.resize((nw, nh), LANCZOS)


# ==============================================================================
# Widget 2: Live Grid Overlay Preview Canvas for Image Splitter
# ==============================================================================
class GridPreviewCanvas(tk.Canvas):
    def __init__(self, master, **kwargs):
        super().__init__(master, bg="#10131A", highlightthickness=0, **kwargs)
        self.preview_pil: Image.Image | None = None
        self.orig_size: tuple[int, int] | None = None
        self.plan: SplitPlan | None = None
        self.show_numbers: bool = True
        self._tk_img = None
        self.bind("<Configure>", lambda e: self.redraw())

    def set_image(self, img: Image.Image):
        img = ImageOps.exif_transpose(img)
        self.orig_size = img.size
        # Keep lightweight preview copy so 12K images redraw smoothly
        thumb = img.convert("RGB")
        thumb.thumbnail((1600, 1600), LANCZOS)
        self.preview_pil = thumb
        self.redraw()

    def set_plan(self, plan: SplitPlan | None, show_numbers: bool = True):
        self.plan = plan
        self.show_numbers = show_numbers
        self.redraw()

    def clear(self):
        self.preview_pil = None
        self.orig_size = None
        self.plan = None
        self._tk_img = None
        self.delete("all")
        self.redraw()

    def redraw(self):
        self.delete("all")
        cw = max(10, self.winfo_width())
        ch = max(10, self.winfo_height())

        if self.preview_pil is None or self.orig_size is None:
            self.create_text(
                cw // 2,
                ch // 2,
                text="点击上方「🖼 选择要拆分的图片」或「📁 批量文件夹」\n\n支持把任意大图 / 4K / 8K / 12K 图片精准等分成\n多张像素大小 100% 一模一样的小图\n\n实时显示蓝色网格切割线，所见即所得",
                fill="#7D8799",
                font=("Microsoft YaHei UI", 10),
                justify="center",
            )
            return

        pw, ph = self.preview_pil.size
        ratio = min(max(50, cw - 28) / pw, max(50, ch - 28) / ph)
        dw = max(1, int(pw * ratio))
        dh = max(1, int(ph * ratio))
        disp = self.preview_pil.resize((dw, dh), LANCZOS)
        self._tk_img = ImageTk.PhotoImage(disp)

        img_x0 = (cw - dw) // 2
        img_y0 = (ch - dh) // 2
        self.create_image(img_x0, img_y0, image=self._tk_img, anchor="nw")

        if self.plan is None:
            return

        orig_w, orig_h = self.orig_size
        # Compute active cut rectangle on display canvas
        if self.plan.align_mode == "crop":
            sx = dw / orig_w
            sy = dh / orig_h
            gx0 = img_x0 + self.plan.crop_offset_x * sx
            gy0 = img_y0 + self.plan.crop_offset_y * sy
            gw = self.plan.work_w * sx
            gh = self.plan.work_h * sy
        else:
            gx0, gy0, gw, gh = float(img_x0), float(img_y0), float(dw), float(dh)

        # Outer cutting frame
        self.create_rectangle(gx0, gy0, gx0 + gw, gy0 + gh, outline="#38BDF8", width=2)

        cell_w = gw / self.plan.cols
        cell_h = gh / self.plan.rows

        # Inner grid lines
        for c in range(1, self.plan.cols):
            lx = gx0 + c * cell_w
            self.create_line(lx, gy0, lx, gy0 + gh, fill="#38BDF8", width=2, dash=(6, 4))
        for r in range(1, self.plan.rows):
            ly = gy0 + r * cell_h
            self.create_line(gx0, ly, gx0 + gw, ly, fill="#38BDF8", width=2, dash=(6, 4))

        # Cell numbering badges (only when cells are big enough to stay legible)
        if self.show_numbers and self.plan.total_tiles <= 100 and cell_w >= 26 and cell_h >= 22:
            idx = 0
            for r in range(self.plan.rows):
                for c in range(self.plan.cols):
                    idx += 1
                    cx = gx0 + (c + 0.5) * cell_w
                    cy = gy0 + (r + 0.5) * cell_h
                    self.create_oval(
                        cx - 12, cy - 11, cx + 12, cy + 11, fill="#0F172A", outline="#38BDF8", width=1
                    )
                    self.create_text(
                        cx, cy, text=str(idx), fill="#F8FAFC", font=("Microsoft YaHei UI", 8, "bold")
                    )


# ==============================================================================
# Main Application: Pro v4 All-in-One Studio (Super-Res + Video + Image Splitter)
# ==============================================================================
class SuperResStudioApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AI 超清与图片拆分工作台 Pro v4 · 4K/8K/12K 图片 + 视频 + 网格等分")
        self.root.geometry("1200x810")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#0F1117")

        # Super-Res state
        self.engine = AIUpscalerEngine(ROOT_DIR / "weights")
        self.input_paths: list[Path] = []
        self.output_dir: Path | None = None
        self.last_saved_dir: Path | None = None
        self.last_upscaled_image_path: Path | None = None
        self.cancel_event = threading.Event()
        self.is_running = False
        self.first_media_size: tuple[int, int] | None = None
        self.first_is_video: bool = False

        # Image Splitter state
        self.split_paths: list[Path] = []
        self.split_first_size: tuple[int, int] | None = None
        self.split_out_dir: Path | None = None
        self.split_last_saved_dir: Path | None = None
        self.split_cancel_event = threading.Event()
        self.split_is_running = False

        self._setup_styles()
        self._build_ui()
        self._update_target_estimate()
        self._update_split_preview()

        if self.engine.cuda_warning:
            self.log(self.engine.cuda_warning)
            self.root.after(400, lambda: messagebox.showwarning("显卡 CUDA 兼容提示", self.engine.cuda_warning))

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#0F1117")
        style.configure("Card.TFrame", background="#181C25")
        style.configure("TLabel", background="#0F1117", foreground="#F1F5F9", font=("Microsoft YaHei UI", 10))
        style.configure("Card.TLabel", background="#181C25", foreground="#E2E8F0", font=("Microsoft YaHei UI", 10))
        style.configure("Sub.TLabel", background="#181C25", foreground="#94A3B8", font=("Microsoft YaHei UI", 9))
        style.configure("AccentText.TLabel", background="#181C25", foreground="#60A5FA", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("GreenText.TLabel", background="#181C25", foreground="#34D399", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Title.TLabel", background="#0F1117", foreground="#FFFFFF", font=("Microsoft YaHei UI", 14, "bold"))

        # Notebook (Tabs) Dark Theme
        style.configure("TNotebook", background="#0F1117", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#181C25",
            foreground="#94A3B8",
            font=("Microsoft YaHei UI", 10, "bold"),
            padding=(18, 9),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#2563EB"), ("active", "#262C3A")],
            foreground=[("selected", "#FFFFFF"), ("active", "#E2E8F0")],
        )

        style.configure(
            "Primary.TButton",
            background="#2563EB",
            foreground="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            padding=(16, 10),
            borderwidth=0,
        )
        style.map("Primary.TButton", background=[("active", "#1D4ED8"), ("disabled", "#334155")])

        style.configure(
            "Teal.TButton",
            background="#0D9488",
            foreground="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            padding=(16, 10),
            borderwidth=0,
        )
        style.map("Teal.TButton", background=[("active", "#0F766E"), ("disabled", "#334155")])

        style.configure(
            "VideoBtn.TButton",
            background="#7C3AED",
            foreground="#FFFFFF",
            font=("Microsoft YaHei UI", 9, "bold"),
            padding=(11, 6),
            borderwidth=0,
        )
        style.map("VideoBtn.TButton", background=[("active", "#6D28D9")])

        style.configure(
            "Danger.TButton",
            background="#DC2626",
            foreground="#FFFFFF",
            font=("Microsoft YaHei UI", 10, "bold"),
            padding=(14, 10),
            borderwidth=0,
        )
        style.map("Danger.TButton", background=[("active", "#B91C1C"), ("disabled", "#334155")])

        style.configure(
            "Secondary.TButton",
            background="#262C3A",
            foreground="#E2E8F0",
            font=("Microsoft YaHei UI", 9),
            padding=(10, 6),
            borderwidth=0,
        )
        style.map("Secondary.TButton", background=[("active", "#333B4D"), ("disabled", "#1E222D")])

        style.configure(
            "TCombobox",
            fieldbackground="#232938",
            background="#232938",
            foreground="#FFFFFF",
            arrowcolor="#FFFFFF",
        )
        style.configure(
            "TCheckbutton",
            background="#181C25",
            foreground="#E2E8F0",
            font=("Microsoft YaHei UI", 9),
        )
        style.map("TCheckbutton", background=[("active", "#181C25")])
        style.configure(
            "TRadiobutton",
            background="#181C25",
            foreground="#E2E8F0",
            font=("Microsoft YaHei UI", 9),
        )
        style.map("TRadiobutton", background=[("active", "#181C25")])
        style.configure(
            "Horizontal.TProgressbar",
            troughcolor="#232938",
            background="#3B82F6",
            thickness=10,
            borderwidth=0,
        )

    def _build_ui(self):
        # Top Header
        header = ttk.Frame(self.root, padding=(18, 12, 18, 6))
        header.pack(fill="x")
        ttk.Label(header, text="AI 超清与图片拆分工作台 Pro v4", style="Title.TLabel").pack(side="left")

        right_hdr = ttk.Frame(header)
        right_hdr.pack(side="right")
        ttk.Button(
            right_hdr, text="导入本地模型(.pth)", style="Secondary.TButton", command=self.import_local_model
        ).pack(side="right", padx=(10, 0))
        ttk.Label(
            right_hdr,
            text=f"● {self.engine.device_label}",
            foreground="#34D399" if self.engine.best_device.type != "cpu" else "#FBBF24",
            background="#0F1117",
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(side="right", pady=4)

        # Two Main Feature Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=16, pady=(2, 14))

        self.tab_superres = ttk.Frame(self.notebook)
        self.tab_splitter = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_superres, text="  ✨ AI 图片 & 视频超分 (4K/8K/12K)  ")
        self.notebook.add(self.tab_splitter, text="  ✂️ 图片等分拆分 (同尺寸多图切割)  ")

        self._build_superres_tab(self.tab_superres)
        self._build_splitter_tab(self.tab_splitter)

    # ==========================================================================
    # TAB 1: AI Image + Video Super-Resolution UI
    # ==========================================================================
    def _build_superres_tab(self, parent: ttk.Frame):
        main = ttk.Frame(parent, padding=(4, 10, 4, 4))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=6)
        main.columnconfigure(1, weight=4)
        main.rowconfigure(0, weight=1)

        # Left Panel
        left = ttk.Frame(main, style="Card.TFrame", padding=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        top_bar = ttk.Frame(left, style="Card.TFrame")
        top_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Button(top_bar, text="🖼 选择图片", style="Secondary.TButton", command=self.select_images).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(top_bar, text="🎬 选择视频", style="VideoBtn.TButton", command=self.select_videos).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(top_bar, text="📁 批量文件夹", style="Secondary.TButton", command=self.select_folder).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(top_bar, text="清空", style="Secondary.TButton", command=self.clear_files).pack(side="left")

        self.zoom_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top_bar,
            text="1:1 原像素对比",
            variable=self.zoom_var,
            command=lambda: self.canvas.set_zoom_mode(self.zoom_var.get()),
        ).pack(side="right")

        self.canvas = CompareCanvas(left)
        self.canvas.grid(row=1, column=0, sticky="nsew")

        bottom_info = ttk.Frame(left, style="Card.TFrame")
        bottom_info.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.file_info_label = ttk.Label(bottom_info, text="当前未选择图片或视频", style="Sub.TLabel")
        self.file_info_label.pack(side="left")
        self.send_split_btn = ttk.Button(
            bottom_info,
            text="✂️ 把超分图送去拆分",
            style="Secondary.TButton",
            command=self.send_upscaled_to_splitter,
            state="disabled",
        )
        self.send_split_btn.pack(side="right", padx=(10, 0))
        self.target_est_label = ttk.Label(bottom_info, text="", style="AccentText.TLabel")
        self.target_est_label.pack(side="right")

        # Right Panel
        right = ttk.Frame(main, style="Card.TFrame", padding=15)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        ttk.Label(right, text="1. 选择 AI 超分引擎模型（视频首选前两项极速模型）", style="Card.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.model_var = tk.StringVar(value=list(MODEL_CONFIGS.keys())[0])
        model_cb = ttk.Combobox(
            right, textvariable=self.model_var, values=list(MODEL_CONFIGS.keys()), state="readonly"
        )
        model_cb.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        model_cb.bind("<<ComboboxSelected>>", lambda e: self._update_target_estimate())

        ttk.Label(right, text="2. 目标超清规格 (2K / 4K / 8K / 12K)", style="Card.TLabel").grid(
            row=2, column=0, sticky="w"
        )
        res_row = ttk.Frame(right, style="Card.TFrame")
        res_row.grid(row=3, column=0, sticky="ew", pady=(4, 8))
        res_row.columnconfigure(0, weight=1)

        self.res_var = tk.StringVar(value="4K 超清 (长边 3840px · 图片/视频首选)")
        res_cb = ttk.Combobox(
            res_row, textvariable=self.res_var, values=list(RESOLUTION_PRESETS.keys()), state="readonly"
        )
        res_cb.grid(row=0, column=0, sticky="ew")
        res_cb.bind("<<ComboboxSelected>>", lambda e: self._on_res_change())

        self.custom_px_var = tk.StringVar(value="3840")
        self.custom_px_entry = ttk.Entry(res_row, textvariable=self.custom_px_var, width=8)
        self.custom_px_entry.bind("<KeyRelease>", lambda e: self._update_target_estimate())

        grid_opt = ttk.Frame(right, style="Card.TFrame")
        grid_opt.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        grid_opt.columnconfigure(0, weight=1)
        grid_opt.columnconfigure(1, weight=1)

        ttk.Label(grid_opt, text="显存分块策略 (Tile)", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Label(grid_opt, text="图片导出格式", style="Card.TLabel").grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.tile_var = tk.StringVar(value="512px (RTX 40/50 独显推荐)")
        ttk.Combobox(
            grid_opt, textvariable=self.tile_var, values=list(TILE_PRESETS.keys()), state="readonly"
        ).grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(3, 0))

        self.fmt_var = tk.StringVar(value="PNG (无损/透明)")
        ttk.Combobox(
            grid_opt,
            textvariable=self.fmt_var,
            values=["PNG (无损/透明)", "JPG (95%高质量/省空间)", "WEBP (95%高画质)"],
            state="readonly",
        ).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(3, 0))

        vid_opt = ttk.Frame(right, style="Card.TFrame")
        vid_opt.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        vid_opt.columnconfigure(0, weight=1)
        vid_opt.columnconfigure(1, weight=1)

        ttk.Label(vid_opt, text="视频编码器 (MP4)", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Label(vid_opt, text="视频压缩画质", style="Card.TLabel").grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.vcodec_var = tk.StringVar(value="自动匹配 (4K用H.264 / 8K用H.265)")
        ttk.Combobox(
            vid_opt,
            textvariable=self.vcodec_var,
            values=[
                "自动匹配 (4K用H.264 / 8K用H.265)",
                "H.264 (MP4 兼容性最强 · 最高4K)",
                "H.265 HEVC (4K/8K 体积更小)",
            ],
            state="readonly",
        ).grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(3, 0))

        self.vqual_var = tk.StringVar(value="高画质推荐 (平衡体积与清晰度)")
        ttk.Combobox(
            vid_opt,
            textvariable=self.vqual_var,
            values=[
                "极致画质 (体积偏大)",
                "高画质推荐 (平衡体积与清晰度)",
                "省空间模式 (适合长视频)",
            ],
            state="readonly",
        ).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(3, 0))

        dev_row = ttk.Frame(right, style="Card.TFrame")
        dev_row.grid(row=6, column=0, sticky="ew", pady=(0, 6))
        dev_row.columnconfigure(1, weight=1)
        ttk.Label(dev_row, text="运算设备：", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.dev_mode_var = tk.StringVar(value="自动优先 GPU 加速")
        ttk.Combobox(
            dev_row,
            textvariable=self.dev_mode_var,
            values=["自动优先 GPU 加速", "强制 CPU 兼容模式"],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        chk_row = ttk.Frame(right, style="Card.TFrame")
        chk_row.grid(row=7, column=0, sticky="ew", pady=(0, 6))
        self.fp16_var = tk.BooleanVar(value=(self.engine.best_device.type == "cuda"))
        ttk.Checkbutton(
            chk_row,
            text="FP16 半精度加速",
            variable=self.fp16_var,
            state="normal" if self.engine.best_device.type == "cuda" else "disabled",
        ).pack(side="left", padx=(0, 14))
        self.audio_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(chk_row, text="视频保留原声音轨", variable=self.audio_var).pack(side="left")

        opt2 = ttk.Frame(right, style="Card.TFrame")
        opt2.grid(row=8, column=0, sticky="ew", pady=(0, 6))
        opt2.columnconfigure(1, weight=1)
        ttk.Label(opt2, text="微细节锐化：", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.sharpen_var = tk.DoubleVar(value=0.0)
        self.sharpen_label = ttk.Label(opt2, text="关闭 (0%)", style="Sub.TLabel", width=10)
        self.sharpen_label.grid(row=0, column=2, sticky="e")
        ttk.Scale(
            opt2,
            from_=0.0,
            to=1.0,
            variable=self.sharpen_var,
            command=lambda v: self.sharpen_label.configure(
                text="关闭 (0%)" if float(v) < 0.05 else f"增强 {int(float(v)*100)}%"
            ),
        ).grid(row=0, column=1, sticky="ew", padx=8)

        ttk.Label(right, text="输出目录（建议选 D 盘，避免占 C 盘空间）", style="Sub.TLabel").grid(
            row=9, column=0, sticky="w"
        )
        out_row = ttk.Frame(right, style="Card.TFrame")
        out_row.grid(row=10, column=0, sticky="ew", pady=(3, 8))
        out_row.columnconfigure(0, weight=1)
        self.out_dir_var = tk.StringVar(value="默认保存在原文件同级 /upscaled")
        ttk.Entry(out_row, textvariable=self.out_dir_var, state="readonly").grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        ttk.Button(out_row, text="更改目录", style="Secondary.TButton", command=self.select_output_dir).grid(
            row=0, column=1
        )

        self.status_var = tk.StringVar(value="就绪：请选择图片或视频并点击下方蓝色按钮")
        ttk.Label(right, textvariable=self.status_var, style="Sub.TLabel", wraplength=400).grid(
            row=11, column=0, sticky="w", pady=(0, 5)
        )
        self.progress_bar = ttk.Progressbar(right, mode="determinate", maximum=100)
        self.progress_bar.grid(row=12, column=0, sticky="ew", pady=(0, 8))

        btn_row = ttk.Frame(right, style="Card.TFrame")
        btn_row.grid(row=13, column=0, sticky="ew", pady=(0, 8))
        self.start_btn = ttk.Button(
            btn_row, text="▶ 开始 AI 超清处理", style="Primary.TButton", command=self.start_processing
        )
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.stop_btn = ttk.Button(
            btn_row, text="停止", style="Danger.TButton", command=self.stop_processing, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=(0, 6))
        self.open_out_btn = ttk.Button(
            btn_row, text="打开成果目录", style="Secondary.TButton", command=self.open_last_output, state="disabled"
        )
        self.open_out_btn.pack(side="right")

        self.log_text = tk.Text(
            right,
            height=6,
            bg="#10131A",
            fg="#94A3B8",
            relief="flat",
            font=("Consolas", 9),
            state="disabled",
            padx=8,
            pady=6,
        )
        self.log_text.grid(row=14, column=0, sticky="nsew")
        right.rowconfigure(14, weight=1)

    # ==========================================================================
    # TAB 2: Exact Identical-Size Image Grid Splitter UI
    # ==========================================================================
    def _build_splitter_tab(self, parent: ttk.Frame):
        main = ttk.Frame(parent, padding=(4, 10, 4, 4))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=6)
        main.columnconfigure(1, weight=4)
        main.rowconfigure(0, weight=1)

        # Left Panel: Live Grid Overlay Preview
        left = ttk.Frame(main, style="Card.TFrame", padding=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        top_bar = ttk.Frame(left, style="Card.TFrame")
        top_bar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Button(
            top_bar, text="🖼 选择要拆分的图片", style="Secondary.TButton", command=self.split_select_images
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            top_bar, text="📁 批量拆分文件夹", style="Secondary.TButton", command=self.split_select_folder
        ).pack(side="left", padx=(0, 6))
        ttk.Button(top_bar, text="清空", style="Secondary.TButton", command=self.split_clear).pack(side="left")

        self.split_show_num_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            top_bar,
            text="显示分块序号",
            variable=self.split_show_num_var,
            command=self._update_split_preview,
        ).pack(side="right")

        self.grid_canvas = GridPreviewCanvas(left)
        self.grid_canvas.grid(row=1, column=0, sticky="nsew")

        bottom_info = ttk.Frame(left, style="Card.TFrame")
        bottom_info.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.split_file_label = ttk.Label(bottom_info, text="当前未选择图片", style="Sub.TLabel")
        self.split_file_label.pack(side="left")
        self.split_plan_label = ttk.Label(bottom_info, text="", style="GreenText.TLabel")
        self.split_plan_label.pack(side="right")

        # Right Panel: Split Controls
        right = ttk.Frame(main, style="Card.TFrame", padding=15)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        # 1. Split Mode
        ttk.Label(right, text="1. 选择拆分方式", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        mode_row = ttk.Frame(right, style="Card.TFrame")
        mode_row.grid(row=1, column=0, sticky="ew", pady=(4, 10))
        self.split_mode_var = tk.StringVar(value="grid")
        ttk.Radiobutton(
            mode_row,
            text="按行列均分（如九宫格/四宫格/任意行×列）",
            variable=self.split_mode_var,
            value="grid",
            command=self._on_split_mode_change,
        ).pack(anchor="w")
        ttk.Radiobutton(
            mode_row,
            text="按固定像素尺寸切块（如每张 1024×1024）",
            variable=self.split_mode_var,
            value="pixel",
            command=self._on_split_mode_change,
        ).pack(anchor="w", pady=(3, 0))

        # 2A. Grid Mode Frame
        self.grid_frame = ttk.Frame(right, style="Card.TFrame")
        self.grid_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.grid_frame.columnconfigure(0, weight=1)

        ttk.Label(self.grid_frame, text="常用网格快捷预设", style="Sub.TLabel").grid(row=0, column=0, sticky="w")
        self.grid_preset_var = tk.StringVar(value="3×3 九宫格 (9张)")
        preset_cb = ttk.Combobox(
            self.grid_frame,
            textvariable=self.grid_preset_var,
            values=list(GRID_PRESETS.keys()),
            state="readonly",
        )
        preset_cb.grid(row=1, column=0, sticky="ew", pady=(3, 8))
        preset_cb.bind("<<ComboboxSelected>>", lambda e: self._on_grid_preset_change())

        rc_row = ttk.Frame(self.grid_frame, style="Card.TFrame")
        rc_row.grid(row=2, column=0, sticky="ew")
        rc_row.columnconfigure(1, weight=1)
        rc_row.columnconfigure(3, weight=1)

        ttk.Label(rc_row, text="纵向行数 (竖切几份)：", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.rows_var = tk.StringVar(value="3")
        rows_sp = ttk.Spinbox(
            rc_row, from_=1, to=50, textvariable=self.rows_var, width=6, command=self._on_rc_manual_change
        )
        rows_sp.grid(row=0, column=1, sticky="ew", padx=(4, 12))
        rows_sp.bind("<KeyRelease>", lambda e: self._on_rc_manual_change())

        ttk.Label(rc_row, text="横向列数 (横切几份)：", style="Card.TLabel").grid(row=0, column=2, sticky="w")
        self.cols_var = tk.StringVar(value="3")
        cols_sp = ttk.Spinbox(
            rc_row, from_=1, to=50, textvariable=self.cols_var, width=6, command=self._on_rc_manual_change
        )
        cols_sp.grid(row=0, column=3, sticky="ew", padx=(4, 0))
        cols_sp.bind("<KeyRelease>", lambda e: self._on_rc_manual_change())

        # 2B. Fixed Pixel Mode Frame (toggled)
        self.pixel_frame = ttk.Frame(right, style="Card.TFrame")
        self.pixel_frame.columnconfigure(1, weight=1)
        self.pixel_frame.columnconfigure(3, weight=1)
        ttk.Label(self.pixel_frame, text="每张小图宽度 (px)：", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.tile_w_var = tk.StringVar(value="1024")
        tw_ent = ttk.Entry(self.pixel_frame, textvariable=self.tile_w_var, width=8)
        tw_ent.grid(row=0, column=1, sticky="ew", padx=(4, 10))
        tw_ent.bind("<KeyRelease>", lambda e: self._update_split_preview())

        ttk.Label(self.pixel_frame, text="每张小图高度 (px)：", style="Card.TLabel").grid(row=0, column=2, sticky="w")
        self.tile_h_var = tk.StringVar(value="1024")
        th_ent = ttk.Entry(self.pixel_frame, textvariable=self.tile_h_var, width=8)
        th_ent.grid(row=0, column=3, sticky="ew", padx=(4, 0))
        th_ent.bind("<KeyRelease>", lambda e: self._update_split_preview())

        # 3. Exact Identical-Size Alignment Policy
        ttk.Label(right, text="2. 不能整除时的同尺寸对齐策略（保证每张大小100%一样）", style="Card.TLabel").grid(
            row=3, column=0, sticky="w"
        )
        self.align_var = tk.StringVar(value=list(ALIGN_MODES.keys())[0])
        align_cb = ttk.Combobox(
            right, textvariable=self.align_var, values=list(ALIGN_MODES.keys()), state="readonly"
        )
        align_cb.grid(row=4, column=0, sticky="ew", pady=(4, 10))
        align_cb.bind("<<ComboboxSelected>>", lambda e: self._update_split_preview())

        # 4. Output format & Naming
        fmt_row = ttk.Frame(right, style="Card.TFrame")
        fmt_row.grid(row=5, column=0, sticky="ew", pady=(0, 10))
        fmt_row.columnconfigure(0, weight=1)
        fmt_row.columnconfigure(1, weight=1)

        ttk.Label(fmt_row, text="导出图片格式", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Label(fmt_row, text="子图命名规则", style="Card.TLabel").grid(row=0, column=1, sticky="w", padx=(6, 0))

        self.split_fmt_var = tk.StringVar(value="PNG (无损/透明)")
        ttk.Combobox(
            fmt_row,
            textvariable=self.split_fmt_var,
            values=["PNG (无损/透明)", "JPG (95%高质量/省空间)", "WEBP (95%高画质)"],
            state="readonly",
        ).grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(3, 0))

        self.split_name_var = tk.StringVar(value="连续编号 (原名_01, _02...)")
        ttk.Combobox(
            fmt_row,
            textvariable=self.split_name_var,
            values=["连续编号 (原名_01, _02...)", "行列坐标 (原名_r01_c01...)"],
            state="readonly",
        ).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(3, 0))

        # 5. Subfolder option & Output directory
        self.split_subfolder_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right,
            text="为每张原图自动创建独立子文件夹存放切图（防文件混杂）",
            variable=self.split_subfolder_var,
        ).grid(row=6, column=0, sticky="w", pady=(0, 8))

        ttk.Label(right, text="切图输出目录（默认保存到原图同级 split_output 文件夹）", style="Sub.TLabel").grid(
            row=7, column=0, sticky="w"
        )
        sout_row = ttk.Frame(right, style="Card.TFrame")
        sout_row.grid(row=8, column=0, sticky="ew", pady=(3, 10))
        sout_row.columnconfigure(0, weight=1)
        self.split_out_var = tk.StringVar(value="默认保存在原图同级 /split_output")
        ttk.Entry(sout_row, textvariable=self.split_out_var, state="readonly").grid(
            row=0, column=0, sticky="ew", padx=(0, 6)
        )
        ttk.Button(sout_row, text="更改目录", style="Secondary.TButton", command=self.split_select_out_dir).grid(
            row=0, column=1
        )

        # Progress & Action Buttons
        self.split_status_var = tk.StringVar(value="就绪：请选择图片并设置行列数，左侧会实时预览切割线")
        ttk.Label(right, textvariable=self.split_status_var, style="Sub.TLabel", wraplength=400).grid(
            row=9, column=0, sticky="w", pady=(0, 5)
        )
        self.split_progress = ttk.Progressbar(right, mode="determinate", maximum=100)
        self.split_progress.grid(row=10, column=0, sticky="ew", pady=(0, 10))

        sbtn_row = ttk.Frame(right, style="Card.TFrame")
        sbtn_row.grid(row=11, column=0, sticky="ew", pady=(0, 10))
        self.split_start_btn = ttk.Button(
            sbtn_row, text="✂️ 开始一键等分拆分", style="Teal.TButton", command=self.start_splitting
        )
        self.split_start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.split_stop_btn = ttk.Button(
            sbtn_row, text="停止", style="Danger.TButton", command=self.stop_splitting, state="disabled"
        )
        self.split_stop_btn.pack(side="left", padx=(0, 6))
        self.split_open_btn = ttk.Button(
            sbtn_row, text="打开切图目录", style="Secondary.TButton", command=self.open_last_split_output, state="disabled"
        )
        self.split_open_btn.pack(side="right")

        self.split_log_text = tk.Text(
            right,
            height=7,
            bg="#10131A",
            fg="#94A3B8",
            relief="flat",
            font=("Consolas", 9),
            state="disabled",
            padx=8,
            pady=6,
        )
        self.split_log_text.grid(row=12, column=0, sticky="nsew")
        right.rowconfigure(12, weight=1)

    # ==========================================================================
    # Super-Res Tab Handlers
    # ==========================================================================
    def _on_res_change(self):
        if RESOLUTION_PRESETS[self.res_var.get()] == -1:
            self.custom_px_entry.grid(row=0, column=1, padx=(6, 0))
        else:
            self.custom_px_entry.grid_forget()
        self._update_target_estimate()

    def _get_target_long_edge(self) -> int | None:
        val = RESOLUTION_PRESETS[self.res_var.get()]
        if val == -1:
            try:
                px = int(self.custom_px_var.get().strip())
                return max(512, min(24576, px))
            except ValueError:
                return 3840
        return val

    def _update_target_estimate(self):
        if not self.first_media_size:
            self.target_est_label.configure(text="")
            return
        w, h = self.first_media_size
        target_long = self._get_target_long_edge()
        model_scale = MODEL_CONFIGS[self.model_var.get()]["scale"]
        tw, th = calc_target_size(w, h, target_long, model_scale, even_dims=self.first_is_video)
        if self.first_is_video:
            warn = "（注意：12K视频耗时极长）" if max(tw, th) > 8192 else ""
            self.target_est_label.configure(text=f"预计输出视频：{tw}×{th} {warn}")
        else:
            mp = (tw * th) / 1_000_000
            self.target_est_label.configure(text=f"预计输出图片：{tw}×{th} ({mp:.1f} MP)")

    def log(self, msg: str):
        def _append():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

        self.root.after(0, _append)

    def set_status(self, text: str):
        self.root.after(0, lambda: self.status_var.set(text))

    def set_progress(self, value: float):
        self.root.after(0, lambda: self.progress_bar.configure(value=value))

    def import_local_model(self):
        path = filedialog.askopenfilename(
            title="选择已下载的 Real-ESRGAN 模型文件 (.pth)",
            filetypes=[("PyTorch 模型权重", "*.pth")],
        )
        if not path:
            return
        src = Path(path)
        dst = self.engine.weights_dir / src.name
        try:
            shutil.copy2(src, dst)
            self.log(f"已导入本地模型权重：{dst.name}")
            messagebox.showinfo("导入成功", f"已导入模型到：\n{dst}")
        except Exception as e:
            messagebox.showerror("导入失败", str(e))

    def select_images(self):
        paths = filedialog.askopenfilenames(
            title="选择图片（支持多选）",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")],
        )
        if paths:
            self.input_paths = [Path(p) for p in paths]
            self._load_first_preview()

    def select_videos(self):
        paths = filedialog.askopenfilenames(
            title="选择视频（支持多选）",
            filetypes=[("视频文件", "*.mp4 *.mov *.mkv *.avi *.webm *.flv *.m4v *.ts *.wmv")],
        )
        if paths:
            self.input_paths = [Path(p) for p in paths]
            self._load_first_preview()

    def select_folder(self):
        folder = filedialog.askdirectory(title="选择包含图片或视频的文件夹")
        if folder:
            found = [
                p
                for p in sorted(Path(folder).iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
            ]
            if not found:
                messagebox.showwarning("未找到媒体", "所选文件夹中没有支持的图片或视频文件。")
                return
            self.input_paths = found
            self._load_first_preview()

    def clear_files(self):
        self.input_paths = []
        self.first_media_size = None
        self.first_is_video = False
        self.last_upscaled_image_path = None
        self.send_split_btn.configure(state="disabled")
        self.canvas.clear()
        self.file_info_label.configure(text="当前未选择图片或视频")
        self.target_est_label.configure(text="")

    def select_output_dir(self):
        folder = filedialog.askdirectory(title="选择输出保存目录（推荐 D 盘）")
        if folder:
            self.output_dir = Path(folder)
            self.out_dir_var.set(str(self.output_dir))

    def open_last_output(self):
        if self.last_saved_dir and self.last_saved_dir.exists():
            open_folder_in_explorer(self.last_saved_dir)

    def send_upscaled_to_splitter(self):
        if self.last_upscaled_image_path and self.last_upscaled_image_path.exists():
            self.split_paths = [self.last_upscaled_image_path]
            self._load_split_first_preview()
            self.notebook.select(self.tab_splitter)

    def _load_first_preview(self):
        first = self.input_paths[0]
        img_cnt = sum(1 for p in self.input_paths if p.suffix.lower() in SUPPORTED_IMAGE_EXTS)
        vid_cnt = sum(1 for p in self.input_paths if p.suffix.lower() in SUPPORTED_VIDEO_EXTS)

        try:
            if is_video_file(first):
                self.first_is_video = True
                self.set_status(f"正在读取视频首帧预览：{first.name} ...")
                self.root.update_idletasks()
                vinfo = probe_video(first)
                self.first_media_size = (vinfo.width, vinfo.height)
                if vinfo.preview_frame is not None:
                    self.canvas.set_before(vinfo.preview_frame)
                extra = f"{vinfo.width}×{vinfo.height}, {vinfo.fps:.1f}fps, {vinfo.duration:.1f}秒"
                summary = (
                    f"🎬 已选视频：{first.name}（{extra}）"
                    if len(self.input_paths) == 1
                    else f"已选 {vid_cnt} 个视频 / {img_cnt} 张图（首项：{first.name}，{extra}）"
                )
                self.file_info_label.configure(text=summary)
                self.set_status("视频已载入，点击下方按钮开始 AI 超清处理")
            else:
                self.first_is_video = False
                with Image.open(first) as im:
                    im = ImageOps.exif_transpose(im)
                    self.first_media_size = im.size
                    self.canvas.set_before(im)
                w, h = self.first_media_size
                summary = (
                    f"🖼 已选图片：{first.name}（{w}×{h}）"
                    if len(self.input_paths) == 1
                    else f"已选 {img_cnt} 张图 / {vid_cnt} 个视频（首项：{first.name}，{w}×{h}）"
                )
                self.file_info_label.configure(text=summary)
                self.set_status("图片已载入，点击下方按钮开始 AI 超清处理")

            self._update_target_estimate()
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            self.set_status("媒体读取失败")

    def start_processing(self):
        if not self.input_paths:
            messagebox.showinfo("提示", "请先点击左上角「选择图片」或「选择视频」。")
            return
        if self.is_running:
            return

        has_vid = any(is_video_file(p) for p in self.input_paths)
        target_long = self._get_target_long_edge()
        if has_vid and target_long is not None and target_long >= 12288:
            ok = messagebox.askyesno(
                "12K 视频提醒",
                "你为视频选择了 12K (12288px) 超分！\n\n"
                "12K 逐帧渲染非常耗时，且大多数播放器无法流畅硬解 12K 视频。\n"
                "视频强烈建议改为 4K 或 8K。\n\n确定仍要继续导出 12K 视频吗？",
            )
            if not ok:
                return

        self.is_running = True
        self.cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.set_progress(0)

        threading.Thread(target=self._worker, daemon=True).start()

    def stop_processing(self):
        if self.is_running:
            self.cancel_event.set()
            self.set_status("正在安全中止任务并清理进程...")

    def _worker(self):
        model_key = self.model_var.get()
        target_long = self._get_target_long_edge()
        tile_size = TILE_PRESETS[self.tile_var.get()]
        sharpen = float(self.sharpen_var.get())
        fmt_choice = self.fmt_var.get()
        vcodec_pref = self.vcodec_var.get()
        vqual_pref = self.vqual_var.get()
        keep_audio = bool(self.audio_var.get())

        force_cpu = self.dev_mode_var.get().startswith("强制 CPU")
        self.engine.set_compute_mode(force_cpu=force_cpu)
        self.engine.set_half_precision(self.fp16_var.get())

        img_ext, pil_fmt, save_kwargs = ".png", "PNG", {"compress_level": 6}
        if fmt_choice.startswith("JPG"):
            img_ext, pil_fmt, save_kwargs = ".jpg", "JPEG", {"quality": 95, "subsampling": 0}
        elif fmt_choice.startswith("WEBP"):
            img_ext, pil_fmt, save_kwargs = ".webp", "WEBP", {"quality": 95}

        if target_long == 2560:
            tag = "2K"
        elif target_long == 3840:
            tag = "4K"
        elif target_long == 7680:
            tag = "8K"
        elif target_long == 12288:
            tag = "12K"
        elif target_long is None:
            tag = f"AI_{MODEL_CONFIGS[model_key]['scale']}x"
        else:
            tag = f"{target_long}px"

        try:
            self.engine.ensure_model(
                model_key, status_cb=self.set_status, progress_cb=self.set_progress
            )
            self.log(f"AI 引擎已就绪：{model_key}（设备：{self.engine.device.type.upper()}）")

            total = len(self.input_paths)
            last_dir = None

            for idx, src_path in enumerate(self.input_paths, start=1):
                if self.cancel_event.is_set():
                    raise InterruptedError("用户已取消")

                t0 = time.time()
                out_folder = self.output_dir if self.output_dir else (src_path.parent / "upscaled")
                out_folder.mkdir(parents=True, exist_ok=True)
                last_dir = out_folder

                if is_video_file(src_path):
                    self.log(f"[{idx}/{total}] 🎬 开始视频超分：{src_path.name}")
                    out_path = out_folder / f"{src_path.stem}_{tag}.mp4"
                    tw, th, frames = upscale_video_streaming(
                        engine=self.engine,
                        src_path=src_path,
                        out_path=out_path,
                        target_long_edge=target_long,
                        tile_size=tile_size,
                        sharpen_strength=sharpen,
                        codec_pref=vcodec_pref,
                        quality_level=vqual_pref,
                        keep_audio=keep_audio,
                        cancel_event=self.cancel_event,
                        status_cb=lambda s, i=idx: self.set_status(f"[{i}/{total}] {s}"),
                        progress_cb=self.set_progress,
                        log_cb=self.log,
                        preview_cb=lambda b, a: self.root.after(0, lambda bi=b, ai=a: self.canvas.set_pair(bi, ai)),
                    )
                    cost = time.time() - t0
                    size_mb = out_path.stat().st_size / (1024 * 1024)
                    self.log(
                        f"视频完成：{out_path.name} ({tw}×{th}, {frames}帧, {size_mb:.1f}MB)，用时 {cost:.1f}秒"
                    )
                else:
                    self.log(f"[{idx}/{total}] 🖼 开始图片超分：{src_path.name}")
                    with Image.open(src_path) as im:
                        im.load()
                        result = self.engine.upscale_image(
                            im,
                            target_long_edge=target_long,
                            tile_size=tile_size,
                            sharpen_strength=sharpen,
                            cancel_event=self.cancel_event,
                            status_cb=lambda s, i=idx: self.set_status(f"[{i}/{total}] {s}"),
                            progress_cb=self.set_progress,
                        )
                    out_path = out_folder / f"{src_path.stem}_{tag}{img_ext}"
                    if pil_fmt == "JPEG" and result.mode != "RGB":
                        result = result.convert("RGB")
                    self.set_status(f"[{idx}/{total}] 正在写入超清图像...")
                    result.save(out_path, format=pil_fmt, **save_kwargs)
                    cost = time.time() - t0
                    size_mb = out_path.stat().st_size / (1024 * 1024)
                    self.log(
                        f"图片完成：{out_path.name} ({result.width}×{result.height}, {size_mb:.1f}MB)，用时 {cost:.1f}秒"
                    )
                    self.last_upscaled_image_path = out_path
                    self.root.after(0, lambda: self.send_split_btn.configure(state="normal"))
                    if idx == 1:
                        self.root.after(0, lambda r=result.copy(): self.canvas.set_after(r))

            self.last_saved_dir = last_dir
            self.set_progress(100)
            self.set_status(f"全部完成！共输出 {total} 个超清文件（可拖动画面中线对比效果）")
            self.root.after(0, lambda: self.open_out_btn.configure(state="normal"))
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "超清处理完成",
                    f"已完成 {total} 个媒体文件的 AI 超分增强！\n\n输出文件夹：\n{last_dir}",
                ),
            )
        except InterruptedError:
            self.log("任务已安全中止。")
            self.set_status("任务已中止")
        except Exception as e:
            self.log(f"出错：{e}")
            self.set_status("运行出错，请查看日志")
            self.root.after(0, lambda err=str(e): messagebox.showerror("处理出错", err))
        finally:
            self.is_running = False
            self.root.after(0, self._reset_buttons)

    def _reset_buttons(self):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

    # ==========================================================================
    # Image Splitter Tab Handlers
    # ==========================================================================
    def _on_split_mode_change(self):
        if self.split_mode_var.get() == "grid":
            self.pixel_frame.grid_forget()
            self.grid_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        else:
            self.grid_frame.grid_forget()
            self.pixel_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self._update_split_preview()

    def _on_grid_preset_change(self):
        val = GRID_PRESETS.get(self.grid_preset_var.get())
        if val is not None:
            r, c = val
            self.rows_var.set(str(r))
            self.cols_var.set(str(c))
        self._update_split_preview()

    def _on_rc_manual_change(self):
        self.grid_preset_var.set("自定义行列数")
        self._update_split_preview()

    def _build_current_split_plan(self, w: int, h: int) -> SplitPlan:
        mode = self.split_mode_var.get()
        align_mode = ALIGN_MODES[self.align_var.get()]
        try:
            r = max(1, min(50, int(self.rows_var.get().strip())))
        except ValueError:
            r = 3
        try:
            c = max(1, min(50, int(self.cols_var.get().strip())))
        except ValueError:
            c = 3
        try:
            fw = max(16, int(self.tile_w_var.get().strip()))
        except ValueError:
            fw = 512
        try:
            fh = max(16, int(self.tile_h_var.get().strip()))
        except ValueError:
            fh = 512
        return compute_split_plan(
            img_w=w,
            img_h=h,
            mode=mode,
            rows=r,
            cols=c,
            fixed_w=fw,
            fixed_h=fh,
            align_mode=align_mode,
        )

    def _update_split_preview(self):
        if not self.split_first_size:
            self.grid_canvas.set_plan(None)
            self.split_plan_label.configure(text="")
            return
        w, h = self.split_first_size
        plan = self._build_current_split_plan(w, h)
        self.grid_canvas.set_plan(plan, show_numbers=self.split_show_num_var.get())
        self.split_plan_label.configure(
            text=f"拆分为 {plan.rows}行×{plan.cols}列 = {plan.total_tiles} 张 | 每张严格 {plan.tile_w}×{plan.tile_h} px"
        )

    def split_log(self, msg: str):
        def _append():
            self.split_log_text.configure(state="normal")
            self.split_log_text.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            self.split_log_text.see("end")
            self.split_log_text.configure(state="disabled")

        self.root.after(0, _append)

    def split_select_images(self):
        paths = filedialog.askopenfilenames(
            title="选择需要拆分的图片（可多选）",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")],
        )
        if paths:
            self.split_paths = [Path(p) for p in paths]
            self._load_split_first_preview()

    def split_select_folder(self):
        folder = filedialog.askdirectory(title="选择包含图片的文件夹")
        if folder:
            found = [
                p
                for p in sorted(Path(folder).iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
            ]
            if not found:
                messagebox.showwarning("未找到图片", "所选文件夹中没有支持的图片文件。")
                return
            self.split_paths = found
            self._load_split_first_preview()

    def split_clear(self):
        self.split_paths = []
        self.split_first_size = None
        self.grid_canvas.clear()
        self.split_file_label.configure(text="当前未选择图片")
        self.split_plan_label.configure(text="")

    def split_select_out_dir(self):
        folder = filedialog.askdirectory(title="选择切图输出目录")
        if folder:
            self.split_out_dir = Path(folder)
            self.split_out_var.set(str(self.split_out_dir))

    def open_last_split_output(self):
        if self.split_last_saved_dir and self.split_last_saved_dir.exists():
            open_folder_in_explorer(self.split_last_saved_dir)

    def _load_split_first_preview(self):
        first = self.split_paths[0]
        try:
            with Image.open(first) as im:
                im = ImageOps.exif_transpose(im)
                self.split_first_size = im.size
                self.grid_canvas.set_image(im)
            w, h = self.split_first_size
            cnt = len(self.split_paths)
            info = (
                f"已选 1 张：{first.name}（原图 {w}×{h}）"
                if cnt == 1
                else f"已选 {cnt} 张图片（预览第 1 张：{first.name}，{w}×{h}）"
            )
            self.split_file_label.configure(text=info)
            self._update_split_preview()
        except Exception as e:
            messagebox.showerror("读取图片失败", str(e))

    def start_splitting(self):
        if not self.split_paths:
            messagebox.showinfo("提示", "请先点击左上角「🖼 选择要拆分的图片」。")
            return
        if self.split_is_running:
            return

        self.split_is_running = True
        self.split_cancel_event.clear()
        self.split_start_btn.configure(state="disabled")
        self.split_stop_btn.configure(state="normal")
        self.split_progress.configure(value=0)

        threading.Thread(target=self._split_worker, daemon=True).start()

    def stop_splitting(self):
        if self.split_is_running:
            self.split_cancel_event.set()
            self.root.after(0, lambda: self.split_status_var.set("正在停止拆分..."))

    def _split_worker(self):
        fmt_choice = self.split_fmt_var.get()
        naming_style = "rc" if self.split_name_var.get().startswith("行列坐标") else "seq"
        make_subfolder = bool(self.split_subfolder_var.get())

        try:
            total_imgs = len(self.split_paths)
            total_exported = 0
            last_dir = None

            for idx, src_path in enumerate(self.split_paths, start=1):
                if self.split_cancel_event.is_set():
                    raise InterruptedError("用户已中止")

                t0 = time.time()
                with Image.open(src_path) as im:
                    im = ImageOps.exif_transpose(im)
                    im.load()
                    w, h = im.size
                    plan = self._build_current_split_plan(w, h)

                    base_out = self.split_out_dir if self.split_out_dir else (src_path.parent / "split_output")
                    target_dir = (base_out / f"{src_path.stem}_{plan.rows}x{plan.cols}") if make_subfolder else base_out
                    last_dir = target_dir

                    self.split_log(
                        f"[{idx}/{total_imgs}] 正在拆分：{src_path.name} ({w}×{h}) → "
                        f"{plan.total_tiles} 张同尺寸小图 ({plan.tile_w}×{plan.tile_h})"
                    )

                    def _prog(done, tot, i=idx):
                        pct = ((i - 1) + done / max(1, tot)) * 100.0 / total_imgs
                        self.root.after(0, lambda v=pct: self.split_progress.configure(value=v))
                        self.root.after(
                            0,
                            lambda d=done, t=tot, ii=i: self.split_status_var.set(
                                f"[{ii}/{total_imgs}] 正在保存第 {d}/{t} 张小图..."
                            ),
                        )

                    saved = split_image_to_files(
                        img=im,
                        out_dir=target_dir,
                        base_name=src_path.stem,
                        plan=plan,
                        fmt_choice=fmt_choice,
                        naming_style=naming_style,
                        cancel_event=self.split_cancel_event,
                        progress_cb=_prog,
                    )

                total_exported += len(saved)
                cost = time.time() - t0
                self.split_log(
                    f"完成：{len(saved)} 张图全部为 {plan.tile_w}×{plan.tile_h} px，用时 {cost:.2f}秒"
                )

            self.split_last_saved_dir = last_dir
            self.root.after(0, lambda: self.split_progress.configure(value=100))
            self.root.after(
                0,
                lambda: self.split_status_var.set(
                    f"拆分完成！共生成 {total_exported} 张大小完全一致的小图"
                ),
            )
            self.root.after(0, lambda: self.split_open_btn.configure(state="normal"))
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "图片拆分完成",
                    f"已成功拆出 {total_exported} 张尺寸完全一致的图片！\n\n输出文件夹：\n{last_dir}",
                ),
            )
        except InterruptedError:
            self.split_log("拆分已中止。")
            self.root.after(0, lambda: self.split_status_var.set("已中止"))
        except Exception as e:
            self.split_log(f"出错：{e}")
            self.root.after(0, lambda: self.split_status_var.set("拆分出错，请查看日志"))
            self.root.after(0, lambda err=str(e): messagebox.showerror("拆分出错", err))
        finally:
            self.split_is_running = False
            self.root.after(0, self._reset_split_buttons)

    def _reset_split_buttons(self):
        self.split_start_btn.configure(state="normal")
        self.split_stop_btn.configure(state="disabled")


def _show_fatal_error(err_text: str):
    log_file = ROOT_DIR / "crash_log.txt"
    try:
        log_file.write_text(err_text, encoding="utf-8")
    except Exception:
        pass
    msg = f"软件启动时发生异常，详情已保存到：{log_file}\n\n{err_text[-1200:]}"
    if platform.system() == "Windows":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, msg, "AI 超清工作台启动出错", 0x10)
            return
        except Exception:
            pass
    print(msg, file=sys.stderr)


def main():
    import traceback
    try:
        if platform.system() == "Windows":
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        root = tk.Tk()
        SuperResStudioApp(root)
        root.mainloop()
    except Exception:
        _show_fatal_error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
