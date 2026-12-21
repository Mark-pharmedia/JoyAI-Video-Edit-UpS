from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = frozenset({"off", "classic", "ai"})

# Sentinel: pick from the decoded frame (x2 if it fits the cap, else letterbox to cap).
AUTO = -1

_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WEIGHTS = _DEPLOY_ROOT / "deps" / "checkpoints" / "upscale" / "RealESRGAN_x2plus.pth"
_AUTO_TILES = (0, 512, 256)


def parse_dim(raw: Any, default: int = AUTO) -> int:
    """Parse a size/tile value. Unset / 'auto' -> default; 0 keeps the old 'match source' meaning."""
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if not text or text == "auto":
        return default
    try:
        return int(text)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    return parse_dim(os.environ.get(key), default)


def resolve_output_size(
    config: EndUpscaleConfig,
    src_h: int,
    src_w: int,
    scale: int = 2,
) -> tuple[int, int]:
    """Return the downlink (width, height) for this decoded frame."""
    if config.out_width > 0 and config.out_height > 0:
        return int(config.out_width), int(config.out_height)
    if config.out_width >= 0 and config.out_height >= 0:
        tw = config.out_width if config.out_width > 0 else src_w
        th = config.out_height if config.out_height > 0 else src_h
        return int(tw), int(th)
    sr_w = max(1, int(src_w) * int(scale))
    sr_h = max(1, int(src_h) * int(scale))
    cap_w = int(config.max_width) if config.max_width > 0 else sr_w
    cap_h = int(config.max_height) if config.max_height > 0 else sr_h
    if sr_w <= cap_w and sr_h <= cap_h:
        return sr_w, sr_h
    return cap_w, cap_h


def resolve_tile_candidates(config: EndUpscaleConfig) -> tuple[int, ...]:
    if config.tile >= 0:
        return (int(config.tile),)
    return _AUTO_TILES


@dataclass(frozen=True)
class EndUpscaleConfig:
    mode: str = "off"
    out_width: int = AUTO
    out_height: int = AUTO
    max_width: int = 1920
    max_height: int = 1080
    tile: int = AUTO
    tile_pad: int = 16
    weights_path: Path = _DEFAULT_WEIGHTS
    fp16: bool = True
    preload: bool = False

    def __post_init__(self) -> None:
        mode = self.mode if self.mode in MODES else "off"
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "weights_path", Path(self.weights_path))

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def describe_target(self) -> str:
        if self.out_width > 0 and self.out_height > 0:
            return f"{self.out_width}x{self.out_height}"
        if self.out_width >= 0 and self.out_height >= 0:
            w = self.out_width if self.out_width > 0 else "src"
            h = self.out_height if self.out_height > 0 else "src"
            return f"{w}x{h}"
        return f"auto(<={self.max_width}x{self.max_height})"

    def describe_tile(self) -> str:
        if self.tile < 0:
            return "auto"
        if self.tile == 0:
            return "full"
        return str(self.tile)

    @classmethod
    def from_env(cls) -> EndUpscaleConfig:
        weights = os.environ.get("JOYOMNI_END_UPSCALE_WEIGHTS", "").strip()
        fp16_raw = os.environ.get("JOYOMNI_END_UPSCALE_FP16", "1").strip().lower()
        preload_raw = os.environ.get("JOYOMNI_END_UPSCALE_PRELOAD", "0").strip().lower()
        return cls(
            mode=os.environ.get("JOYOMNI_END_UPSCALE_MODE", "off").strip().lower(),
            out_width=_env_int("JOYOMNI_END_UPSCALE_WIDTH", AUTO),
            out_height=_env_int("JOYOMNI_END_UPSCALE_HEIGHT", AUTO),
            max_width=_env_int("JOYOMNI_END_UPSCALE_MAX_WIDTH", 1920),
            max_height=_env_int("JOYOMNI_END_UPSCALE_MAX_HEIGHT", 1080),
            tile=_env_int("JOYOMNI_END_UPSCALE_TILE", AUTO),
            tile_pad=_env_int("JOYOMNI_END_UPSCALE_TILE_PAD", 16),
            weights_path=Path(weights) if weights else _DEFAULT_WEIGHTS,
            fp16=fp16_raw not in {"0", "false", "no"},
            preload=preload_raw in {"1", "true", "yes"},
        )

    @classmethod
    def from_args(cls, args: Any) -> EndUpscaleConfig:
        base = cls.from_env()
        mode = getattr(args, "end_upscale_mode", None) or base.mode
        w = getattr(args, "end_upscale_width", None)
        h = getattr(args, "end_upscale_height", None)
        weights = getattr(args, "end_upscale_weights", None)
        return cls(
            mode=mode,
            out_width=base.out_width if w is None else parse_dim(w, base.out_width),
            out_height=base.out_height if h is None else parse_dim(h, base.out_height),
            max_width=base.max_width,
            max_height=base.max_height,
            tile=base.tile,
            tile_pad=base.tile_pad,
            weights_path=Path(weights) if weights else base.weights_path,
            fp16=base.fp16,
            preload=base.preload,
        )
