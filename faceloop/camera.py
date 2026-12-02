"""A camera sensor as a step: each pixel keeps only the one colour its Bayer
filter lets through, then full colour is rebuilt with a real demosaicing
algorithm (OpenCV's): bilinear (zipper edges, false colour), VNG (variable
number of gradients, as dcraw used) or edge-aware. Same size, picture in
place; the filter grid starts at the top-left corner."""
from __future__ import annotations

import numpy as np
import torch

PATTERNS = ("rggb", "bggr", "grbg", "gbrg")
METHODS = ("bilinear", "vng", "ea")
# OpenCV's (older) names count from the second row, second column
_CODE = {"rggb": "BG", "bggr": "RG", "grbg": "GB", "gbrg": "GR"}
_SITE = {"rggb": ((0, 0), (0, 1), (1, 0), (1, 1)), "bggr": ((1, 1), (0, 1), (1, 0), (0, 0)),
         "grbg": ((0, 1), (0, 0), (1, 1), (1, 0)), "gbrg": ((1, 0), (0, 0), (1, 1), (0, 1))}   # R, G, G, B


def have() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


def mosaic(a: np.ndarray, pattern: str) -> np.ndarray:
    """(H, W, 3) uint8 -> (H, W) uint8: one colour per pixel, as the sensor saw it."""
    (ry, rx), (g1y, g1x), (g2y, g2x), (by, bx) = _SITE[pattern]
    m = np.empty(a.shape[:2], np.uint8)
    m[ry::2, rx::2] = a[ry::2, rx::2, 0]
    m[g1y::2, g1x::2] = a[g1y::2, g1x::2, 1]
    m[g2y::2, g2x::2] = a[g2y::2, g2x::2, 1]
    m[by::2, bx::2] = a[by::2, bx::2, 2]
    return m


def demosaic_frame(a: np.ndarray, step: dict) -> np.ndarray:
    import cv2
    pattern, method = step.get("pattern", "rggb"), step.get("method", "bilinear")
    m = mosaic(a, pattern)
    code = f"COLOR_Bayer{_CODE[pattern]}2RGB" + {"bilinear": "", "vng": "_VNG", "ea": "_EA"}[method]
    return cv2.cvtColor(m, getattr(cv2, code))


def sensor(x: torch.Tensor, step: dict) -> torch.Tensor:
    """(N, 3, H, W) in 0..1 -> the same through a Bayer sensor and back."""
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    out = np.stack([demosaic_frame(np.ascontiguousarray(a), step) for a in u8])
    return torch.from_numpy(out).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    if s.get("pattern", "rggb") not in PATTERNS:
        raise RecipeError(f"{where}: sensor pattern must be one of {', '.join(PATTERNS)}")
    if s.get("method", "bilinear") not in METHODS:
        raise RecipeError(f"{where}: demosaicing must be one of {', '.join(METHODS)}")
    extra = set(s) - {"op", "pattern", "method"}
    if extra:
        raise RecipeError(f"{where}: a sensor step doesn't take {', '.join(sorted(extra))}")
    if not have():
        raise RecipeError(f"{where}: the camera sensor step needs OpenCV (use Update, or pip install opencv-python-headless)")


def describe(s: dict) -> str:
    return f"sensor {s.get('pattern', 'rggb').upper()} {s.get('method', 'bilinear')}"


def slug(s: dict) -> str:
    return "bayer" + ("" if s.get("pattern", "rggb") == "rggb" else s["pattern"]) + \
        ("" if s.get("method", "bilinear") == "bilinear" else s["method"])
