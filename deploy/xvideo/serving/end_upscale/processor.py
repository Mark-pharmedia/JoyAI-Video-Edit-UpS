from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from .config import MODES, EndUpscaleConfig, resolve_output_size, resolve_tile_candidates


def _cv2():
    import cv2
    return cv2


def _letterbox_rgb(frame: np.ndarray, out_w: int, out_h: int, interpolation: int) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    if src_w == out_w and src_h == out_h:
        return frame
    cv2 = _cv2()
    scale = min(out_w / src_w, out_h / src_h)
    nw = max(1, int(round(src_w * scale)))
    nh = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=interpolation)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    ox = (out_w - nw) // 2
    oy = (out_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _classic_rgb(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    cv2 = _cv2()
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


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
    except ImportError:
        return False
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text


class EndUpscaleProcessor:
    def __init__(self, config: EndUpscaleConfig) -> None:
        self.config = config
        self.mode = config.mode
        self._lock = threading.Lock()
        self._model: Any = None
        self._device = "cpu"
        self._scale = 2
        self._init_error: Optional[str] = None
        self._tile_resolved: Optional[int] = None
        self._microbatch_resolved: Optional[int] = None
        self._logged_plan: Any = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def set_mode(self, mode: Any) -> bool:
        """Switch mode at runtime; takes effect on the next chunk."""
        if mode not in MODES:
            return False
        if mode != self.mode:
            self.mode = mode
            self._logged_plan = None
            print(f"#####[STREAM] {self.describe()}", flush=True)
        return True

    def describe(self) -> str:
        if not self.enabled:
            return "end-upscale: off"
        tile = self.config.describe_tile()
        if self._tile_resolved is not None:
            tile = "full" if self._tile_resolved == 0 else str(self._tile_resolved)
        return (
            f"end-upscale: {self.mode} -> {self.config.describe_target()} "
            f"(tile={tile}, weights={self.config.weights_path.name})"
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
        import torch

        if self.mode == "off" or frames_rgb.size == 0:
            return frames_rgb
        out = self.apply_tensor(torch.from_numpy(np.ascontiguousarray(frames_rgb)))
        return np.ascontiguousarray(out.detach().cpu().numpy())

    def apply_tensor(self, frames_u8: Any) -> Any:
        """frames_u8: (T,H,W,3) uint8 RGB tensor. Returns same layout, possibly new size/device."""
        mode = self.mode
        if mode == "off" or frames_u8.numel() == 0:
            return frames_u8
        if mode == "ai":
            try:
                self._ensure_model()
            except Exception:
                pass
        _, h, w, _ = frames_u8.shape
        out_w, out_h = resolve_output_size(self.config, int(h), int(w), scale=self._scale)
        if mode == "classic":
            out = self._classic_tensor(frames_u8, out_w, out_h)
            self._log_plan(int(w), int(h), out_w, out_h)
            return out
        if mode == "ai":
            try:
                out = self._ai_tensor(frames_u8, out_w, out_h)
                self._log_plan(int(w), int(h), out_w, out_h)
                return out
            except Exception as exc:  # noqa: BLE001
                print(f"#####[STREAM] end-upscale AI fallback classic: {exc!r}", flush=True)
                out = self._classic_tensor(frames_u8, out_w, out_h)
                self._log_plan(int(w), int(h), out_w, out_h)
                return out
        return frames_u8

    def _log_plan(self, src_w: int, src_h: int, out_w: int, out_h: int) -> None:
        tile = self._tile_resolved
        tile_s = "pending" if tile is None else ("full" if tile == 0 else str(tile))
        key = (self.mode, src_w, src_h, out_w, out_h, tile_s)
        if key == self._logged_plan:
            return
        self._logged_plan = key
        print(
            f"#####[STREAM] end-upscale resolved: {self.mode} "
            f"{src_w}x{src_h} -> {out_w}x{out_h} tile={tile_s}",
            flush=True,
        )

    def _classic_tensor(self, frames_u8: Any, out_w: int, out_h: int) -> Any:
        import torch

        arr = frames_u8.detach().cpu().numpy()
        out = np.empty((arr.shape[0], out_h, out_w, 3), dtype=np.uint8)
        for i in range(arr.shape[0]):
            out[i] = _classic_rgb(arr[i], out_w, out_h)
        result = torch.from_numpy(out)
        if frames_u8.device.type != "cpu":
            result = result.to(frames_u8.device, non_blocking=True)
        return result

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

    def _ai_tensor(self, frames_u8: Any, out_w: int, out_h: int) -> Any:
        import torch
        import torch.nn.functional as F

        descriptor, device, scale = self._ensure_model()
        dtype = torch.float16 if device == "cuda" and self.config.fp16 else torch.float32
        nchw = frames_u8.permute(0, 3, 1, 2).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        nchw = nchw.mul_(1.0 / 255.0)
        if dtype == torch.float16:
            nchw = nchw.to(dtype)

        sr = self._sr_with_fallback(descriptor, nchw)
        sr = sr.float().clamp_(0, 1)
        fitted = _letterbox_nchw(sr, out_w, out_h, F)
        out = fitted.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
        return out.permute(0, 2, 3, 1).contiguous()

    def _sr_with_fallback(self, descriptor: Any, nchw: Any) -> Any:
        import torch

        tiles = list(resolve_tile_candidates(self.config))
        if self._tile_resolved is not None:
            tiles = [self._tile_resolved] + [t for t in tiles if t != self._tile_resolved]

        last_exc: BaseException | None = None
        t_count = int(nchw.shape[0])
        for tile in tiles:
            for mb in self._microbatch_candidates(t_count, tile):
                try:
                    with torch.inference_mode():
                        out = self._run_sr(descriptor, nchw, tile, mb)
                    stored_mb = 0 if mb == t_count else mb
                    if self._tile_resolved != tile or self._microbatch_resolved != stored_mb:
                        self._tile_resolved = tile
                        self._microbatch_resolved = stored_mb
                        self._logged_plan = None
                        print(
                            f"#####[STREAM] end-upscale AI plan: tile="
                            f"{'full' if tile == 0 else tile} microbatch="
                            f"{'all' if stored_mb == 0 else stored_mb}",
                            flush=True,
                        )
                    return out
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if not _is_oom(exc):
                        raise
                    print(
                        f"#####[STREAM] end-upscale AI OOM tile="
                        f"{'full' if tile == 0 else tile} microbatch={mb}: {exc!r}",
                        flush=True,
                    )
                    if nchw.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self._tile_resolved = None
                    self._microbatch_resolved = None
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("end-upscale AI produced no output")

    def _microbatch_candidates(self, t_count: int, tile: int) -> list[int]:
        if tile > 0:
            return [1]
        ordered: list[int] = []
        if self._tile_resolved == tile and self._microbatch_resolved is not None:
            preferred = t_count if self._microbatch_resolved == 0 else min(self._microbatch_resolved, t_count)
            ordered.append(max(1, preferred))
        for mb in (t_count, 2, 1):
            mb = max(1, min(int(mb), t_count))
            if mb not in ordered:
                ordered.append(mb)
        return ordered

    def _run_sr(self, descriptor: Any, nchw: Any, tile: int, microbatch: int) -> Any:
        import torch

        run = descriptor.model if hasattr(descriptor, "model") else descriptor
        chunks = []
        for i in range(0, nchw.shape[0], microbatch):
            piece = nchw[i : i + microbatch]
            if tile > 0:
                tiled = [self._tiled(descriptor, piece[j : j + 1], tile, self.config.tile_pad) for j in range(piece.shape[0])]
                chunks.append(torch.cat(tiled, dim=0) if len(tiled) > 1 else tiled[0])
            else:
                chunks.append(run(piece))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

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


def _letterbox_nchw(tensor: Any, out_w: int, out_h: int, F: Any) -> Any:
    _, _, h, w = tensor.shape
    if w == out_w and h == out_h:
        return tensor
    scale = min(out_w / w, out_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    down = (nw * nh) < (w * h)
    if down:
        resized = F.interpolate(tensor, size=(nh, nw), mode="area")
    else:
        resized = F.interpolate(tensor, size=(nh, nw), mode="bilinear", align_corners=False)
    if nw == out_w and nh == out_h:
        return resized
    canvas = tensor.new_zeros((tensor.shape[0], tensor.shape[1], out_h, out_w))
    ox = (out_w - nw) // 2
    oy = (out_h - nh) // 2
    canvas[:, :, oy : oy + nh, ox : ox + nw] = resized
    return canvas
