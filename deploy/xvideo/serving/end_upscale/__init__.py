"""Post-decode end-stage upscale (classic / Real-ESRGAN) for streaming downlink."""

from .config import EndUpscaleConfig
from .processor import EndUpscaleProcessor

__all__ = ["EndUpscaleConfig", "EndUpscaleProcessor"]