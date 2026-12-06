"""Apple's own upscalers, through a small Swift program
(faceloop/native/apple_upscale.swift, compiled with swiftc the first time):

vt-fast   VideoToolbox low-latency super resolution (macOS 26): Apple's
          real-time machine-learning upscaler, made for live video. x2 from
          frames of about 162x216 up to 540x720 (bigger: only x1.5 or
          nothing; smaller: nothing).
vt-best   VideoToolbox super resolution (macOS 26), its still-image model:
          slower, restores more detail; x4. macOS downloads the model the
          first time it's used.
metalfx   MetalFX spatial upscaling (macOS 13), on the GPU: the
          edge-adaptive upscaler Apple made for games; not AI.

Frames go to it and come back as 8-bit codes, as EEDI2's and NNEDI3's do.
One helper process per method and frame size stays open for the pass.
"""
from __future__ import annotations

import atexit
import subprocess
import sys
import threading
from collections import OrderedDict

import numpy as np
import torch

METHODS = ("vt-fast", "vt-best", "metalfx")
SCALES = {"vt-fast": (2,), "vt-best": (4,), "metalfx": (2, 3, 4)}   # what macOS 26 offers on an M6
NAMES = {"vt-fast": "VideoToolbox low-latency super resolution", "vt-best": "VideoToolbox super resolution",
         "metalfx": "MetalFX spatial upscaling"}
KEEP = 4                      # helper processes kept open (a pass uses one or two sizes per step)

_lock = threading.Lock()
_helpers: OrderedDict = OrderedDict()


def _program():
    from .native.build import program
    return program("faceloop-apple", "apple_upscale.swift")


class Helper:
    """One running helper: method, input size and output size fixed."""

    def __init__(self, exe, method: str, iw: int, ih: int, ow: int, oh: int):
        self.size_in, self.size_out = (iw, ih), (ow, oh)
        self.lock = threading.Lock()
        self.proc = subprocess.Popen([str(exe), method, str(iw), str(ih), str(ow), str(oh)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._messages, daemon=True).start()
        first = self.proc.stdout.readline().decode(errors="replace").strip()
        if not first.startswith("ok"):
            self.close()
            raise RuntimeError(f"{NAMES[method]}: " + (first[len("error "):] if first.startswith("error ")
                                                       else f"the helper stopped ({first or 'no answer'})"))
        self.detail = first[3:]

    def _messages(self):
        """The helper's own lines (a model download) go on; the frameworks'
        debug chatter on the same stream (Core ML's compile flags) doesn't."""
        for line in self.proc.stderr:
            text = line.decode(errors="replace").rstrip()
            if text.startswith(("VideoToolbox:", "MetalFX:")):
                print(text, file=sys.stderr, flush=True)

    def run(self, bgra: np.ndarray) -> np.ndarray:
        """(H,W,4) uint8 BGRA -> (OH,OW,4)."""
        ow, oh = self.size_out
        n = ow * oh * 4
        with self.lock:
            self.proc.stdin.write(np.ascontiguousarray(bgra).tobytes())
            self.proc.stdin.flush()
            got = bytearray()
            while len(got) < n:
                part = self.proc.stdout.read(n - len(got))
                if not part:
                    err = self.proc.stdout.read().decode(errors="replace").strip()
                    raise RuntimeError("Apple's upscaler stopped: " + (err.removeprefix("error ") or "no output"))
                got += part
        return np.frombuffer(bytes(got), np.uint8).reshape(oh, ow, 4)

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def _helper(method: str, iw: int, ih: int, ow: int, oh: int) -> Helper:
    key = (method, iw, ih, ow, oh)
    with _lock:
        h = _helpers.get(key)
        if h is not None and h.proc.poll() is None:
            _helpers.move_to_end(key)
            return h
        if sys.platform != "darwin":
            raise RuntimeError(f"{NAMES[method]} is Apple's, so it only runs on a Mac")
        h = Helper(_program(), method, iw, ih, ow, oh)
        _helpers[key] = h
        while len(_helpers) > KEEP:
            _helpers.popitem(last=False)[1].close()
        return h


@atexit.register
def close_all():
    """End every helper (run_pass calls it when a pass ends)."""
    with _lock:
        for h in _helpers.values():
            h.close()
        _helpers.clear()


def upscale(x: torch.Tensor, method: str, scale: int) -> torch.Tensor:
    """(N,3,H,W) encoded frames in 0..1 -> (N,3,H*scale,W*scale), on x's device."""
    if method not in METHODS:
        raise ValueError(f"unknown Apple upscaler {method!r}")
    n, _, h, w = x.shape
    helper = _helper(method, w, h, w * scale, h * scale)
    rgb = (x.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    bgra = np.empty((n, h, w, 4), np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
    out = np.stack([helper.run(f) for f in bgra])[..., [2, 1, 0]]
    return torch.from_numpy(np.ascontiguousarray(out)).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255
