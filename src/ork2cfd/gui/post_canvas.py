"""Responsive in-GUI image viewer widget for CFD post-processing contours & streamlines."""

from __future__ import annotations

import contextlib
from pathlib import Path

import customtkinter as ctk
from PIL import Image


class PostPlotCanvas(ctk.CTkFrame):
    """Displays high-res CFD post-processing PNGs scaled cleanly to fit the tab."""

    def __init__(self, master, *, dark: bool = True) -> None:
        super().__init__(master, fg_color="#0f172a" if dark else "#f8fafc", corner_radius=6)
        self._dark = dark
        self._image_path: Path | None = None
        self._pil_image: Image.Image | None = None
        self._ctk_image: ctk.CTkImage | None = None
        self._resize_after_id: str | None = None

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._label = ctk.CTkLabel(
            self,
            text=(
                "No CFD post-processing images loaded yet.\n"
                "Run CFD, open a solved .work project, or click 'Generate Plots'."
            ),
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8" if dark else "#475569",
            justify="center",
        )
        self._label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.bind("<Configure>", self._on_configure)

    @property
    def current_path(self) -> Path | None:
        return self._image_path

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.configure(fg_color="#0f172a" if dark else "#f8fafc")
        if self._pil_image is None:
            self._label.configure(text_color="#94a3b8" if dark else "#475569")

    def clear(self, message: str | None = None) -> None:
        self._image_path = None
        self._pil_image = None
        self._ctk_image = None
        self._label.configure(
            image=None,
            text=message
            or (
                "No CFD post-processing images loaded yet.\n"
                "Run CFD, open a solved .work project, or click 'Generate Plots'."
            ),
            text_color="#94a3b8" if self._dark else "#475569",
        )

    def show_image(self, image_path: Path | None) -> bool:
        """Load and render `image_path` fitted cleanly to the canvas."""
        if image_path is None or not Path(image_path).exists():
            self.clear()
            return False
        try:
            with Image.open(image_path) as img:
                self._pil_image = img.convert("RGBA")
            self._image_path = Path(image_path)
            self._render_fitted()
            return True
        except Exception as exc:
            self.clear(f"Failed to load image '{Path(image_path).name}': {exc}")
            return False

    def _on_configure(self, _event=None) -> None:
        if self._pil_image is None:
            return
        if self._resize_after_id is not None:
            with contextlib.suppress(Exception):
                self.after_cancel(self._resize_after_id)
        self._resize_after_id = self.after(60, self._render_fitted)

    def _render_fitted(self) -> None:
        self._resize_after_id = None
        if self._pil_image is None or not self.winfo_exists():
            return
        avail_w = max(self.winfo_width() - 20, 360)
        avail_h = max(self.winfo_height() - 20, 220)
        iw, ih = self._pil_image.size
        scale = min(avail_w / max(iw, 1), avail_h / max(ih, 1))
        disp_w = max(1, int(iw * scale))
        disp_h = max(1, int(ih * scale))

        self._ctk_image = ctk.CTkImage(
            light_image=self._pil_image,
            dark_image=self._pil_image,
            size=(disp_w, disp_h),
        )
        self._label.configure(image=self._ctk_image, text="")
