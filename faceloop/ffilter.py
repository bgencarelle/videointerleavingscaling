"""ffmpeg's own video filters, run on single frames through PyAV.

Nothing here filters anything itself: a frame goes into an ffmpeg filter
graph (the filters and their options exactly as ffmpeg names them, see
https://ffmpeg.org/ffmpeg-filters.html) and comes back out. ffmpeg converts
to whatever pixel format a filter works in, and back, itself.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def _opts(o: dict) -> str:
    return ":".join(f"{k}={v}" for k, v in o.items())


def run(a: np.ndarray, chain: list[tuple[str, dict]], second: np.ndarray | None = None) -> np.ndarray:
    """(H, W, 3) uint8 RGB through the filters in `chain` ((name, options)
    pairs, in order) and back as (H, W, 3) uint8 RGB. `second` is a picture
    for the last filter's second input (paletteuse's palette).

    In ffmpeg's own order (libavfilter's buffersrc / buffersink): the frame
    goes in, the output is asked for; only if the graph answers that it needs
    more (EAGAIN) is it told the input has ended, and asked again. If it ends
    without a frame (EOF), the error says which filter, with which options, on
    what size of frame."""
    import av
    try:
        return _run_once(a, chain, second)
    except av.error.EOFError as e:
        names = ", ".join(f"{n}({_opts(o)})" for n, o in chain)
        raise RuntimeError(f"ffmpeg's {names} ended without a frame for a {a.shape[1]}x{a.shape[0]} frame "
                           f"({e})") from e


_UNFREED = 0   # graphs run since the last collection (PyAVs without Graph.threads)


def _new_graph():
    """A filter graph that filters on the calling thread only. Left to itself
    ffmpeg gives every graph a pool of one thread per core, and Python only
    frees a graph (its nodes point back at it) when its cycle collector next
    runs: frames filtered 8 at a time piled up thousands of idle threads, past
    macOS's limit for one process, which killed it. We already filter frames
    side by side, so one thread a graph loses nothing. A PyAV too old to set
    that gets its graphs collected every few frames instead."""
    import av
    global _UNFREED
    g = av.filter.Graph()
    try:
        g.threads = 1
    except AttributeError:
        _UNFREED += 1
        if _UNFREED >= 16:
            import gc
            _UNFREED = 0
            gc.collect()
    return g


def _run_once(a, chain, second):
    import av
    g = _new_graph()
    h, w = a.shape[:2]
    tb = Fraction(1, 25)
    src = g.add_buffer(width=w, height=h, format="rgb24", time_base=tb)
    nodes = [src] + [g.add(name, _opts(o)) for name, o in chain]
    for x, y in zip(nodes, nodes[1:]):
        x.link_to(y)
    src2 = None
    if second is not None:
        src2 = g.add_buffer(width=second.shape[1], height=second.shape[0], format="rgb24", time_base=tb)
        src2.link_to(nodes[-1], 0, 1)
    out = g.add("format", "rgb24")
    sink = g.add("buffersink")
    nodes[-1].link_to(out)
    out.link_to(sink)
    g.configure()
    f = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")
    f.pts = 0
    src.push(f)
    if src2 is not None:
        p = av.VideoFrame.from_ndarray(np.ascontiguousarray(second), format="rgb24")
        p.pts = 0
        src2.push(p)
        src2.push(None)
    try:
        return sink.pull().to_ndarray()    # most filters hand it back at once
    except av.error.BlockingIOError:
        src.push(None)                      # the rest once told there's no more
        return sink.pull().to_ndarray()


def available(name: str) -> bool:
    try:
        import av
        return name in av.filter.filters_available
    except ImportError:
        return False


_POOL = None


def _pool():
    import os
    from concurrent.futures import ThreadPoolExecutor
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)))
    return _POOL


def map_indices(n: int, fn) -> list:
    """fn(0) ... fn(n - 1), side by side."""
    return list(_pool().map(fn, range(n)))


def map_frames(x, fn):
    """(N, 3, H, W) floats in 0..1 -> fn on each frame as (H, W, 3) uint8, side
    by side on the CPU -> the same shape back, on x's device."""
    import torch
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    outs = list(_pool().map(fn, list(u8)))
    return torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0
