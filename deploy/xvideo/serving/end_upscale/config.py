from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MODES = frozenset({"off", "classic", "ai"})

_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WEIGHTS = _DEPLOY_ROOT / "deps" / "checkpoints" / "upscale" / "RealESRGAN_x2plus.pth"


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class EndUpscaleConfig:
    mode: str = "off"
    out_width: int = 0
    out_height: int = 0
    tile: int = 512
    tile_pad: int = 16
    weights_path: Path = _DEFAULT_WEIGHTS
    fp16: bool = True
    preload: bool = False

    def __post_init__(self) -> None:
        mode = self.mode if self.mode in _MODES else "off"
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "weights_path", Path(self.weights_path))

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @classmethod
    def from_env(cls) -> EndUpscaleConfig:
        weights = os.environ.get("JOYOMNI_END_UPSCALE_WEIGHTS", "").strip()
        fp16_raw = os.environ.get("JOYOMNI_END_UPSCALE_FP16", "1").strip().lower()
        preload_raw = os.environ.get("JOYOMNI_END_UPSCALE_PRELOAD", "0").strip().lower()
        return cls(
            mode=os.environ.get("JOYOMNI_END_UPSCALE_MODE", "off").strip().lower(),
            out_width=_env_int("JOYOMNI_END_UPSCALE_WIDTH", 0),
            out_height=_env_int("JOYOMNI_END_UPSCALE_HEIGHT", 0),
            tile=_env_int("JOYOMNI_END_UPSCALE_TILE", 512),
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
            out_width=int(w if w is not None else base.out_width),
            out_height=int(h if h is not None else base.out_height),
            tile=base.tile,
            tile_pad=base.tile_pad,
            weights_path=Path(weights) if weights else base.weights_path,
            fp16=base.fp16,
            preload=base.preload,
        )