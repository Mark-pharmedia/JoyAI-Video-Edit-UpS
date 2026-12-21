from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from xvideo.serving.end_upscale.config import (
    AUTO,
    EndUpscaleConfig,
    resolve_output_size,
    resolve_tile_candidates,
)


def test_auto_480_uses_native_x2():
    cfg = EndUpscaleConfig(mode="ai")
    assert cfg.out_width == AUTO
    assert resolve_output_size(cfg, 480, 840) == (1680, 960)


def test_auto_720_caps_at_1080():
    cfg = EndUpscaleConfig(mode="ai")
    assert resolve_output_size(cfg, 720, 1248) == (1920, 1080)


def test_force_1080():
    cfg = EndUpscaleConfig(mode="ai", out_width=1920, out_height=1080)
    assert resolve_output_size(cfg, 480, 840) == (1920, 1080)


def test_match_source():
    cfg = EndUpscaleConfig(mode="ai", out_width=0, out_height=0)
    assert resolve_output_size(cfg, 480, 840) == (840, 480)


def test_auto_tile_candidates():
    cfg = EndUpscaleConfig(mode="ai")
    assert resolve_tile_candidates(cfg) == (0, 512, 256)
    assert resolve_tile_candidates(EndUpscaleConfig(tile=0)) == (0,)
    assert resolve_tile_candidates(EndUpscaleConfig(tile=512)) == (512,)


if __name__ == "__main__":
    test_auto_480_uses_native_x2()
    test_auto_720_caps_at_1080()
    test_force_1080()
    test_match_source()
    test_auto_tile_candidates()
    print("ok")
