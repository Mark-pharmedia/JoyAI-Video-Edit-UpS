from __future__ import annotations

import threading
from typing import Any, Optional

import cv2
import numpy as np

from .config import MODES, EndUpscaleConfig


def _letterbox_rgb(frame: np.ndarray, out_w: int, out_h: int, interpolation: int) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    if src_w == out_w and src_h == out_h:
        return frame
    scale = min(out_w / src_w, out_h / src_h)
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=interpolation)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    ox = (out_w - nw) // 2
    oy = (out_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _target_size(config: EndUpscaleConfig, src_h: int, src_w: int) -> tuple[int, int]:
    tw = config.out_width if config.out_width > 0 else src_w
    th = config.out_height if config.out_height > 0 else src_h
    return tw, th


def _classic_rgb(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    if out_w == src_w and out_h == src_h:
        blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=0.9, sigmaY=0.9)
        return cv2.addWeighted(frame, 1.85, blurred, -0.85, 0)

    interp_up = cv2.INTER_LANCZOS4
    interp_down = cv2.INTER_AREA
    relation = (out_w * out_h) - (src_w * src_h)
    interp = interp_up if relation > 0 else interp_down
    scaled = _letterbox_rgb(frame, out_w, out_h, interp)
    blurred = cv2.GaussianBlur(scaled, (0, 0), sigmaX=1.1, sigmaY=1.1)
    return cv2.addWeighted(scaled, 2.15, blurred, -1.15, 0)


class EndUpscaleProcessor:
    def __init__(self, config: EndUpscaleConfig) -> None:
        self.config = config
        self.mode = config.mode
        self._lock = threading.Lock()
        self._model: Any = None
        self._device = "cpu"
        self._scale = 2
        self._init_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def set_mode(self, mode: Any) -> bool:
        """Switch mode at runtime; takes effect on the next chunk."""
        if mode not in MODES:
            return False
        if mode != self.mode:
            self.mode = mode
            print(f"#####[STREAM] {self.describe()}", flush=True)
        return True

    def describe(self) -> str:
        if not self.enabled:
            return "end-upscale: off"
        tw = self.config.out_width or "auto"
        th = self.config.out_height or "auto"
        return (
            f"end-upscale: {self.mode} -> {tw}x{th} "
            f"(tile={self.config.tile}, weights={self.config.weights_path.name})"
        )

    def warmup_log(self) -> None:
        if not self.enabled:
            return
        print(f"#####[STREAM] {self.describe()}", flush=True)
        if self.config.mode == "ai" and self.config.preload:
            try:
                self._ensure_model()
                print(f"#####[STREAM] end-upscale AI preloaded on {self._device}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"#####[STREAM] end-upscale AI preload failed: {exc!r}", flush=True)

    def apply_batch(self, frames_rgb: np.ndarray) -> np.ndarray:
        """frames_rgb: (T,H,W,3) uint8 RGB."""
        mode = self.mode  # one mode per chunk: every frame must share a size
        if mode == "off" or frames_rgb.size == 0:
            return frames_rgb
        _, h, w, _ = frames_rgb.shape
        out_w, out_h = _target_size(self.config, h, w)
        out = np.empty((frames_rgb.shape[0], out_h, out_w, 3), dtype=np.uint8)
        for i in range(frames_rgb.shape[0]):
            out[i] = self._apply_one(frames_rgb[i], out_w, out_h, mode)
        return out

    def _apply_one(self, frame: np.ndarray, out_w: int, out_h: int, mode: str) -> np.ndarray:
        if mode == "classic":
            return _classic_rgb(frame, out_w, out_h)
        if mode == "ai":
            try:
                return self._ai_rgb(frame, out_w, out_h)
            except Exception as exc:  # noqa: BLE001
                print(f"#####[STREAM] end-upscale AI fallback classic: {exc!r}", flush=True)
                return _classic_rgb(frame, out_w, out_h)
        return frame

    def _ensure_model(self) -> tuple[Any, str, int]:
        with self._lock:
            if self._model is not None:
                return self._model, self._device, self._scale
            if self._init_error is not None:
                raise RuntimeError(self._init_error)
            path = self.config.weights_path
            if not path.is_file():
                self._init_error = f"weights not found: {path}"
                raise RuntimeError(self._init_error)
            try:
                import torch
                from spandrel import ModelLoader
            except ImportError as exc:
                self._init_error = f"pip install -r deploy/requirements-upscale.txt ({exc})"
                raise RuntimeError(self._init_error) from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            loader = ModelLoader()
            descriptor = loader.load_from_file(str(path))
            scale = int(getattr(descriptor, "scale", 2) or 2)
            model = descriptor.model.to(torch.device(device))
            if device == "cuda" and self.config.fp16:
                model = model.half()
            model.eval()
            self._model = descriptor
            self._device = device
            self._scale = scale
            return self._model, self._device, self._scale

    def _ai_rgb(self, frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
        import torch

        descriptor, device, _scale = self._ensure_model()
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dtype = torch.float16 if device == "cuda" and self.config.fp16 else torch.float32
        tensor = torch.from_numpy(rgb).to(device=device, dtype=dtype)
        tensor = tensor.mul_(1.0 / 255.0).permute(2, 0, 1).unsqueeze(0)

        with torch.inference_mode():
            if self.config.tile > 0:
                sr = self._tiled(descriptor, tensor, self.config.tile, self.config.tile_pad)
            else:
                sr = descriptor.model(tensor) if hasattr(descriptor, "model") else descriptor(tensor)

        out = sr.detach().float().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_rgb = (out * 255.0).round().astype(np.uint8)
        eh, ew = enhanced_rgb.shape[:2]
        if ew == out_w and eh == out_h:
            return enhanced_rgb
        interp = cv2.INTER_AREA if (ew * eh) > (out_w * out_h) else cv2.INTER_LINEAR
        return _letterbox_rgb(enhanced_rgb, out_w, out_h, interp)

    def _tiled(self, descriptor: Any, tensor: Any, tile: int, tile_pad: int) -> Any:
        import torch

        _, _, h, w = tensor.shape
        if h <= tile and w <= tile:
            return descriptor.model(tensor) if hasattr(descriptor, "model") else descriptor(tensor)

        scale = int(getattr(descriptor, "scale", self._scale) or self._scale)
        out = torch.zeros(
            (1, 3, h * scale, w * scale),
            device=tensor.device,
            dtype=tensor.dtype,
        )
        run = descriptor.model if hasattr(descriptor, "model") else descriptor
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0 = max(y - tile_pad, 0)
                x0 = max(x - tile_pad, 0)
                y1 = min(y + tile + tile_pad, h)
                x1 = min(x + tile + tile_pad, w)
                chunk = tensor[:, :, y0:y1, x0:x1]
                out_chunk = run(chunk)
                oy = y * scale
                ox = x * scale
                cy0 = (y - y0) * scale
                cx0 = (x - x0) * scale
                th = min(tile * scale, out.shape[2] - oy)
                tw = min(tile * scale, out.shape[3] - ox)
                out[:, :, oy : oy + th, ox : ox + tw] = out_chunk[:, :, cy0 : cy0 + th, cx0 : cx0 + tw]
        return out