"""Deleting without losing what's worth keeping.

Everything faceloop deletes on request (passes, models, presets) goes to the
Trash, as the Finder does, not straight off the disk, unless the setting
says to delete straight away (the space comes back at once, nothing to Put Back). A pass can also be
slimmed instead: its saved frames go to the Trash, and the folder keeps what
lets you judge and repeat the pass later: recipe.json, notes, the log, drift
readings, the contact sheets, and a few example frames from its last save
(in examples/). It stays in Results, where Load its recipe still works.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

EXAMPLES = 4          # frames kept from the last save
TRIMMED = "trimmed.json"
EXAMPLES_DIR = "examples"
WORKING = (".work", ".contact", ".batches", ".done.json")   # made while running; rebuilt if it runs again


# ------------------------------------------------------------------ trash
def delete_now(paths) -> None:
    """Delete outright (the setting for when the space is wanted back at once)."""
    for p in map(Path, paths):
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)


def to_trash(paths) -> None:
    """Move files or folders to the Trash (on the Mac: the Finder's, so Put
    Back works where macOS offers it). Raises OSError if that can't be done;
    nothing is ever deleted outright instead."""
    paths = [Path(p) for p in paths if Path(p).exists() or Path(p).is_symlink()]
    if not paths:
        return
    if platform.system() == "Darwin":
        _mac_trash(paths)
    else:
        for p in paths:
            _xdg_trash(p)


def _mac_trash(paths: list[Path]) -> None:
    if Path("/usr/bin/trash").exists():     # macOS 15 and later
        r = subprocess.run(["/usr/bin/trash", *map(str, paths)], capture_output=True, text=True)
        if r.returncode == 0 and not any(p.exists() for p in paths):
            return
    items = ", ".join(f'POSIX file "{_as(p)}"' for p in paths if p.exists())
    if not items:
        return
    r = subprocess.run(["osascript", "-e", f'tell application "Finder" to delete {{{items}}}'],
                       capture_output=True, text=True)
    left = [p for p in paths if p.exists()]
    if left:
        raise OSError(f"couldn't move to the Trash: {left[0]} ({(r.stderr or '').strip() or 'Finder refused'})")


def _as(p: Path) -> str:
    return str(p.resolve()).replace("\\", "\\\\").replace('"', '\\"')


def _xdg_trash(p: Path) -> None:
    """The freedesktop.org Trash (Linux desktops): files/ plus a .trashinfo."""
    home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Trash"
    (home / "files").mkdir(parents=True, exist_ok=True)
    (home / "info").mkdir(parents=True, exist_ok=True)
    name, k = p.name, 1
    while (home / "files" / name).exists() or (home / "info" / f"{name}.trashinfo").exists():
        k += 1
        name = f"{p.name}.{k}"
    (home / "info" / f"{name}.trashinfo").write_text(
        f"[Trash Info]\nPath={p.resolve()}\nDeletionDate={_dt.datetime.now():%Y-%m-%dT%H:%M:%S}\n", encoding="utf-8")
    shutil.move(str(p), str(home / "files" / name))


# ------------------------------------------------------------------ slimming a pass
def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    for dirpath, _dirs, names in os.walk(p):
        for n in names:
            try:
                total += os.stat(os.path.join(dirpath, n)).st_size
            except OSError:
                pass
    return total


def _frames(d: Path) -> list[Path]:
    try:
        return sorted(Path(e.path) for e in os.scandir(d) if e.is_file() and not e.name.startswith("."))
    except OSError:
        return []


def example_frames(folder: Path, n: int = EXAMPLES) -> list[Path]:
    """n frames spread evenly through the pass's last saved loop."""
    from .engine import save_dirs
    dirs = save_dirs(folder)
    if not dirs:
        return []
    frames = _frames(list(dirs.values())[-1])
    if len(frames) <= n:
        return frames
    return [frames[round(i * (len(frames) - 1) / (n - 1))] for i in range(n)] if n > 1 else frames[:1]


def plan(folder: Path) -> dict:
    """What slimming would keep and move to the Trash, with sizes."""
    from .engine import save_dirs
    folder = Path(folder)
    gone = list(save_dirs(folder).values()) + [folder / w for w in WORKING if (folder / w).exists()]
    examples = example_frames(folder)
    total = _size(folder)
    gone_bytes = sum(_size(p) for p in gone)
    ex_bytes = sum(p.stat().st_size for p in examples)
    return {"trash": [str(p) for p in gone], "trash_bytes": gone_bytes,
            "examples": [str(p) for p in examples], "keep_bytes": total - gone_bytes + ex_bytes,
            "total_bytes": total, "trimmed": (folder / TRIMMED).exists(),
            "sheets": len([p for p in (folder / "contact").glob("*") if p.suffix in (".png", ".webp")])
            + len(list(folder.glob("contact_*.png")))}


def trim(folder: Path, trash=to_trash) -> dict:
    """Copy the examples into examples/, then move the saved frames (and the
    working files) to the Trash. The recipe, notes, log, drift readings and
    contact sheets stay. Returns plan() as it was done."""
    folder = Path(folder)
    p = plan(folder)
    if not p["trash"]:
        raise ValueError("this pass has no saved frames left to remove")
    ex = folder / EXAMPLES_DIR
    ex.mkdir(exist_ok=True)
    kept = []
    for src in map(Path, p["examples"]):
        dst = ex / f"{src.parent.name}_{src.name}"
        shutil.copy2(src, dst)
        kept.append(dst.name)
    trash([Path(x) for x in p["trash"]])
    info = {"date": _dt.datetime.now().isoformat(timespec="seconds"), "freed_bytes": p["trash_bytes"],
            "saved_loops": [Path(x).name for x in p["trash"] if not Path(x).name.startswith(".")],
            "examples": kept}
    try:   # a second slimming (an older pass with more saves found later) adds up
        old = json.loads((folder / TRIMMED).read_text(encoding="utf-8"))
        info["saved_loops"] = old.get("saved_loops", []) + info["saved_loops"]
        info["freed_bytes"] += old.get("freed_bytes", 0)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    (folder / TRIMMED).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return p


def trimmed_info(folder: Path) -> dict | None:
    try:
        d = json.loads((Path(folder) / TRIMMED).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    d["examples"] = [str(Path(folder) / EXAMPLES_DIR / n) for n in d.get("examples", [])
                     if (Path(folder) / EXAMPLES_DIR / n).exists()]
    return d
