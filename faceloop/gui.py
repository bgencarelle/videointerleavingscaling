"""The local GUI: a small web server on this Mac only, plus a queue worker.

    python -m faceloop gui            # opens http://127.0.0.1:8765 in the browser

Only the Python standard library is used for the server. It listens on
127.0.0.1 only and refuses requests whose Host header isn't localhost, so
other devices and web pages can't reach it.

State (queue, last folders, the page as it was left) lives in ./state/, presets in ./presets/.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import mimetypes
import os
import platform
import re
import subprocess
import threading
import time
import traceback
import uuid
import webbrowser

import torch
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import lineage, save_stem, work_bytes, WORK_MARGIN, _bytes_in, Controls, describe_recipe, Progress, StopRequested, pick_device, plan_sizes, run_pass, save_dirs, source_identity
from .drift import read as drift_read
from .imageio import _natural_key, list_frames, load_alpha, probe
from .matte import CLEAN as MATTE_CLEAN, NUMBER_FROM as MATTE_NUMBER_FROM, MatteJob, plan as matte_plan, recheck as matte_recheck
from .models import ModelManager
from .retain import trimmed_info
from .recipe import Recipe, RecipeError
from .sizes import Size
from .throttle import THROTTLE, cap_gpu_memory

REPO = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("web")


BOOT_ID = uuid.uuid4().hex[:8]   # changes at every start; the page reloads when it does


def _run(cmd, **kw):
    """subprocess.run with an empty stdin: a faceloop started with nohup over
    ssh keeps the closed ssh terminal as its stdin after you log out, and a
    Python started from it then fails ("can't initialize sys standard
    streams: Bad file descriptor")."""
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.run(cmd, **kw)


def _sane_std_fds() -> None:
    """Point stdin at /dev/null, and stdout/stderr too if they're gone, so a
    process restarted in place (or started from this one) doesn't inherit
    a dead ssh terminal."""
    def point_at_null(fd, mode):
        try:
            nul = os.open(os.devnull, mode)   # may itself get fd when fd is closed
            if nul != fd:
                os.dup2(nul, fd)
                os.close(nul)
        except OSError:
            pass
    point_at_null(0, os.O_RDONLY)
    for fd in (1, 2):
        try:
            os.fstat(fd)
            os.write(fd, b"")
        except OSError:
            point_at_null(fd, os.O_WRONLY)


def _exec_self() -> None:
    """Replace this process with a fresh faceloop GUI started the same way
    (same port, --lan, device), without opening a browser tab or making a
    new access key. The listening socket isn't inherited, so the port is
    free for the new process."""
    import sys
    args = [a for a in getattr(sys, "orig_argv", [sys.executable, *sys.argv]) if a != "--new-key"]
    args = _as_gui(args)
    if "gui" in args and "--no-browser" not in args:
        args.append("--no-browser")
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:  # noqa: BLE001
            pass
    _sane_std_fds()
    os.execv(sys.executable, args)


def _as_gui(args: list[str]) -> list[str]:
    """A GUI started with `faceloop mattes` restarts as `faceloop gui --tab
    mattes` (mattes would only open a browser tab once the port is free)."""
    for i in range(len(args) - 2):
        if args[i] == "-m" and args[i + 1] == "faceloop" and args[i + 2] == "mattes":
            return [*args[:i + 2], "gui", "--tab", "mattes", *args[i + 3:]]
    return args


# ---------------------------------------------------------------- other instances
_GUI_ARGS = re.compile(r"(?:^|\s)-m\s+faceloop\s+(?:gui|mattes)(?:\s|$)")


def _ps(column: str) -> dict[int, tuple[int, str]]:
    """pid -> (uid, column) for every process."""
    r = _run(["ps", "-A", "-ww", "-o", f"pid=,uid=,{column}="], capture_output=True, text=True, timeout=10)
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = (int(parts[1]), parts[2])
    return out


def other_instances(only: set[int] | None = None) -> list[tuple[int, int]]:
    """(pid, port) of every other faceloop GUI this user runs on this
    machine, whatever port or folder it was started from (only: limit to
    these pids, for tests). A GUI is a Python process (by its executable,
    not its arguments) running `-m faceloop gui` or `-m faceloop mattes`;
    a shell, ssh or grep whose command line only mentions that is never one."""
    try:
        exe, args = _ps("comm"), _ps("args")
    except (OSError, subprocess.SubprocessError):
        return []
    me, uid, found = os.getpid(), os.getuid(), []
    for pid, (owner, cmd) in sorted(args.items()):
        if pid == me or owner != uid or (only is not None and pid not in only):
            continue
        if not os.path.basename(exe.get(pid, (0, ""))[1]).lower().startswith("python"):
            continue
        m = _GUI_ARGS.search(cmd)
        if not m or re.search(r"(?:^|\s)-c(?:\s|$)", cmd[:m.start()]):   # python -c ... -m: not a module run
            continue
        port = re.search(r"--port[=\s]+(\d+)", cmd[m.end():])
        found.append((pid, int(port.group(1)) if port else 8765))
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:   # a child of ours that has exited but not been reaped yet counts as gone
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def stop_instance(pid: int, port: int, own_port: int | None = None, grace: float = 120,
                  term_wait: float = 10) -> str:
    """Ask a faceloop GUI to quit the clean way (a running pass stops at a
    resume point and stays queued, as `faceloop stop`); if it doesn't answer
    or hasn't gone after grace seconds, SIGTERM, then SIGKILL."""
    import signal
    import urllib.request
    how = "asked to quit"
    if port == own_port:   # not serving: the port is ours
        grace, how = 0, "not answering"
    else:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/quit", data=b"{}",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:  # noqa: BLE001  (old, hung, or not ours on that port)
            grace, how = 0, "not answering"
    t = time.time()
    while time.time() - t < grace:
        if not _alive(pid):
            return f"pid {pid} (port {port}) quit"
        time.sleep(0.5)
    for sig, wait in ((signal.SIGTERM, term_wait), (signal.SIGKILL, 5)):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return f"pid {pid} (port {port}) quit"
        except PermissionError:
            return f"pid {pid} (port {port}) can't be stopped from here"
        t = time.time()
        while time.time() - t < wait:
            if not _alive(pid):
                return f"pid {pid} (port {port}) {how}; {sig.name} stopped it"
            time.sleep(0.2)
    return f"pid {pid} (port {port}) is still running"


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _doing(p) -> dict:
    """What a pass is doing besides frames through steps (activity.py), and
    for how long, while it lasts."""
    return {"doing": p.activity, "doing_for": round(time.time() - p.activity_since)} if p.activity else {}


def _fmt_gb(n: float) -> str:
    gb = n / 1024 ** 3
    return f"{gb:.1f} GB" if gb >= 1 else f"{n / 1024 ** 2:.0f} MB"


def _wh(text: str) -> tuple[int, int]:
    """'810x1080' -> (810, 1080)"""
    w, h = str(text).lower().split("x")
    return int(w), int(h)


def _upto(r: "Recipe", res: dict, at: int) -> None:
    """An estimate cut to a pass that stops once it has saved cycle `at`
    (a chain's handoff): its cycles and saves up to there."""
    saves = len([p for p in r.save_points() if p <= at])
    pf = res["sec_per_frame_finish"] + (res.get("sec_per_frame_write") or 0)
    whole = res["sec_per_frame_cycle"] * r.iterations + pf * res["saves"] + (res.get("sec_per_frame_lead") or 0)
    part = res["sec_per_frame_cycle"] * at + pf * saves + (res.get("sec_per_frame_lead") or 0)
    if whole > 0:
        res["est_seconds"] *= part / whole
    res["est_bytes"] *= saves / max(1, res["saves"])
    res["saves"], res["stops_at"] = saves, at


def _fmt_secs(s):
    if s is None:
        return ""
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else (f"{m}m {sec:02d}s" if m else f"{sec}s")


class JsonFile:
    def __init__(self, path: Path, default):
        self.path = path
        self.default = default
        self.lock = threading.Lock()

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return json.loads(json.dumps(self.default))

    def write(self, data):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(self.path)


# ----------------------------------------------------------------- how the last run ended
RUNNING = "running.json"          # in state/: there while faceloop runs; a clean quit or restart removes it
TERMINAL_MAX = 8_000_000          # state/gui-terminal.txt (faceloop.sh's output file) is cut back past this …
TERMINAL_KEEP = 2_000_000         # … to its last this many bytes


def git_head() -> str | None:
    """The commit this checkout is on, or None."""
    if not (REPO / ".git").exists():
        return None
    try:
        r = _run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _gpu_bytes(device) -> int | None:
    try:
        if device.type == "mps":
            return int(torch.mps.driver_allocated_memory())
        if device.type == "cuda":
            return int(torch.cuda.memory_reserved())
    except Exception:  # noqa: BLE001
        pass
    return None


def trim_terminal_log(path: Path, most: int = TERMINAL_MAX, keep: int = TERMINAL_KEEP) -> bool:
    """Cut faceloop.sh's terminal file back to its last `keep` bytes once
    it's over `most`. In place (same file, rewritten from the start, then
    truncated), as launchd or nohup keep it open and append to it: a new
    file would leave them writing to the old, deleted one."""
    path = Path(path)
    try:
        size = path.stat().st_size
        if size <= most:
            return False
        with open(path, "r+b") as f:
            f.seek(size - keep)
            tail = f.read()
            nl = tail.find(b"\n")
            tail = b"--- cut: older output dropped ---\n" + (tail[nl + 1:] if nl >= 0 else tail)
            f.seek(0)
            f.write(tail)
            f.truncate()
        return True
    except OSError:
        return False


def mark_running(state_dir: Path, head: str | None) -> None:
    try:
        Path(state_dir).mkdir(parents=True, exist_ok=True)
        (Path(state_dir) / RUNNING).write_text(json.dumps({
            "pid": os.getpid(), "started": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "git": (head or "")[:7]}))
    except OSError:
        pass


DIAGNOSTIC_DIRS = (Path.home() / "Library/Logs/DiagnosticReports", Path("/Library/Logs/DiagnosticReports"))


def _reports_since(since: float, pid: int | None, dirs=DIAGNOSTIC_DIRS) -> list[str]:
    """macOS's crash and memory reports written since `since` that concern
    faceloop: a Python crash report, or a JetsamEvent (macOS ending
    processes for lack of memory) naming faceloop's process."""
    out = []
    for d in dirs:
        try:
            files = [p for p in Path(d).iterdir() if p.is_file() and p.stat().st_mtime >= since]
        except OSError:
            continue
        for p in sorted(files, key=lambda p: p.stat().st_mtime):
            name = p.name.lower()
            when = _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%H:%M:%S")
            if name.startswith("jetsamevent"):
                try:
                    text = p.read_text(errors="replace")
                except OSError:
                    continue
                mine = pid is not None and re.search(rf'"pid"\s*:\s*{pid}\b', text)
                out.append(f"{p} ({when}: macOS ended processes for lack of memory"
                           + ("; faceloop's is among them)" if mine else ")"))
            elif name.startswith("python") and pid is not None:
                try:
                    head = p.read_text(errors="replace")[:4000]
                except OSError:
                    continue
                if re.search(rf'"pid"\s*:\s*{pid}\b|\[{pid}\]', head):
                    out.append(f"{p} ({when}: a crash report for faceloop's process)")
    return out


def last_exit(state_dir: Path, logbook, weights_dir: Path | None = None, dirs=DIAGNOSTIC_DIRS) -> str | None:
    """At start-up: if the last faceloop here didn't quit or restart
    cleanly (it was killed: out of memory, a crash in native code, power),
    one line on when, what it last logged, what it was preparing for the
    Neural Engine (that then stays on the GPU: models.coreml), and macOS's
    reports from then. None after a clean exit."""
    try:
        info = json.loads((Path(state_dir) / RUNNING).read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        info = {}
    last = logbook.text(last=1).strip()
    lines = [f"faceloop didn't quit cleanly last time (started {info.get('started', '?')}"
             + (f", code {info['git']}" if info.get("git") else "") + "): "
             + (f"the last thing it logged was {last}" if last else "nothing was logged")]
    if weights_dir is not None:
        from .models import coreml
        for root in (Path(weights_dir) / "coreml", Path(weights_dir) / "irn" / "coreml"):
            for c in coreml.crashed_before(root):
                lines.append(f"  it was preparing {c.get('what', '?')} for the Neural Engine (since {c.get('started', '?')}); "
                             "that stays on the GPU from now on (Models, Neural Engine: Try again)")
    try:
        since = _dt.datetime.strptime(info.get("started", ""), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        since = None
    if since is not None:
        reps = _reports_since(since, info.get("pid"), dirs)
        lines += [f"  macOS report: {r}" for r in reps] or [
            "  macOS wrote no crash or memory report for it (a power cut, a forced restart or a kill -9 leave none)"]
    return "\n".join(lines)


# ----------------------------------------------------------------- queue
class Logbook:
    """Everything worth sending when something goes wrong, in one place for
    the Log tab: pass log lines, estimates, full errors, and anything
    printed to the terminal. Kept in state/log.txt (trimmed as it grows)."""

    KEEP = 4000          # lines shown / kept after trimming
    TRIM_AT = 3_000_000  # bytes

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def add(self, text: str, who: str = "") -> None:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        out = []
        for line in str(text).rstrip("\n").split("\n"):
            line = line.split("\r")[-1].rstrip()
            if not line:
                continue
            m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)", line)
            ts, msg = (m.group(1), m.group(2)) if m else (stamp, line)
            out.append(f"[{ts}] {who + ' · ' if who else ''}{msg}")
        if not out:
            return
        with self.lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write("\n".join(out) + "\n")
                if self.path.stat().st_size > self.TRIM_AT:
                    keep = self.path.read_text(encoding="utf-8", errors="replace").splitlines()[-self.KEEP:]
                    self.path.write_text("\n".join(keep) + "\n", encoding="utf-8")
            except OSError:
                pass

    def since(self, offset: int) -> tuple[str, int, bool]:
        """(text after byte `offset`, file size, whether the log was trimmed
        or cleared since: then the text is the whole log)."""
        with self.lock:
            try:
                size = self.path.stat().st_size
                if offset > size or offset < 0:
                    offset, reset = 0, True
                else:
                    reset = offset == 0
                with open(self.path, "rb") as f:
                    f.seek(offset)
                    data = f.read()
            except OSError:
                return "", 0, True
        text = data.decode("utf-8", errors="replace")
        if reset:
            text = "\n".join(text.splitlines()[-self.KEEP:])
        return text, size, reset

    def text(self, last: int | None = None) -> str:
        with self.lock:
            try:
                lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                return ""
        return "\n".join(lines[-(last or self.KEEP):])

    def clear(self) -> None:
        with self.lock:
            try:
                self.path.write_text("", encoding="utf-8")
            except OSError:
                pass


class _Tee:
    """Copies what's written to the terminal into the logbook, line by line."""

    def __init__(self, stream, book: Logbook, who: str):
        self.stream, self.book, self.who, self.buf = stream, book, who, ""

    def write(self, data):
        try:
            self.stream.write(data)
        except Exception:  # noqa: BLE001
            pass
        self.buf += data
        if "\n" in self.buf:
            done, self.buf = self.buf.rsplit("\n", 1)
            self.book.add(done, self.who)
        return len(data)

    def flush(self):
        try:
            self.stream.flush()
        except Exception:  # noqa: BLE001
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def environment() -> str:
    """One block describing this Mac and the software, for bug reports."""
    import os
    import sys
    from . import __version__
    rows = [f"faceloop {__version__}"]
    try:
        commit = _run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        if commit:
            rows.append(f"git: {commit}")
    except Exception:  # noqa: BLE001
        pass
    mac = platform.mac_ver()[0]
    rows.append(f"system: {'macOS ' + mac if mac else platform.platform()}, {platform.machine()}, "
                f"Python {sys.version.split()[0]}")
    try:
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
        if chip:
            rows.append(f"chip: {chip}, {os.cpu_count()} cores")
    except Exception:  # noqa: BLE001
        pass
    try:
        from .engine import total_ram_bytes
        rows.append(f"memory: {total_ram_bytes() / 1024 ** 3:.0f} GB")
    except Exception:  # noqa: BLE001
        pass
    vers = [f"torch {torch.__version__}"]
    for mod in ("coremltools", "spandrel", "numpy", "PIL"):
        try:
            vers.append(f"{mod} {__import__(mod).__version__}")
        except Exception:  # noqa: BLE001
            vers.append(f"{mod} -")
    rows.append("packages: " + ", ".join(vers))
    try:
        from .imageio import webp_backend
        rows.append(f"webp: {webp_backend()[1]}")
    except Exception:  # noqa: BLE001
        pass
    d = THROTTLE.describe()
    rows.append(f"leave for the Mac: {d.get('level', '?')}" + (f", {d['memory']}" if d.get("memory") else ""))
    return "\n".join(rows)


class Queue:
    """Jobs run one after another. Finished frames are skipped on resume,
    so a job that was running when the app quit simply continues."""

    def __init__(self, app: "App", store: JsonFile):
        self.app = app
        self.store = store
        self.lock = threading.RLock()
        self.jobs: list[dict] = store.read()
        for j in self.jobs:
            if j["status"] in ("running", "paused"):
                j["status"] = "queued"
                j["message"] = "will resume where it stopped"
        self.current: dict | None = None
        self.removed: list[tuple[int, dict]] = []
        self.hold = False   # set while restarting: no new pass starts
        self.controls: Controls | None = None
        self.progress: Progress | None = None
        self.wake = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _save(self):
        self.store.write(self.jobs)

    def add(self, recipe: dict, source: str, out: str, estimate: dict | None,
            after: str | None = None, at_cycle: int | None = None, stop_at: int | None = None,
            handoff: int | None = None) -> dict:
        """after: the id of the pass whose output this one runs on (a chain):
        it waits for that pass to be done, then takes its saved loop at
        at_cycle (None: its last) as its source. stop_at: this pass stops once
        it has saved that cycle, where the next one takes over (the rest of it
        is left for Continue). handoff: the cycle the next pass takes, saved
        losslessly."""
        r = Recipe.from_dict(recipe)
        chain = None
        if source:   # a saved loop of an earlier pass: the names it came through, for showing
            try:
                chain = source_identity(Path(source)).get("chain")
            except Exception:  # noqa: BLE001
                chain = None
        job = {"id": uuid.uuid4().hex[:8], "recipe": r.to_dict(), "source": source, "out": out,
               **({"chain": chain} if chain else {}),
               "status": "queued", "created": _now(), "message": "", "estimate": estimate,
               "folder": None, "started": None, "finished": None,
               **({"after": after, "at_cycle": at_cycle} if after else {})}
        if stop_at:
            job["stop_at"] = stop_at
        if handoff:
            job["handoff"] = handoff
        with self.lock:
            self.jobs.append(job)
            self._save()
        self.wake.set()
        return job

    UNDO_KEEP = 20   # removed jobs Undo can bring back (this session)

    def undo_remove(self, jid: str) -> dict:
        with self.lock:
            for k, (i, j) in enumerate(self.removed):
                if j["id"] == jid:
                    del self.removed[k]
                    self.jobs.insert(min(i, len(self.jobs)), j)
                    self._save()
                    if j["status"] == "queued":
                        self.wake.set()
                    return j
        raise ValueError("that job can't be brought back any more")

    def find(self, jid: str) -> dict:
        for j in self.jobs:
            if j["id"] == jid:
                return j
        raise KeyError(jid)

    def action(self, jid: str, what: str):
        with self.lock:
            j = self.find(jid)
            running = self.current is j
            if what == "pause" and running and self.controls:
                self.controls.pause()
                j["status"] = "paused"
            elif what == "resume" and running and self.controls:
                self.controls.resume()
                j["status"] = "running"
            elif what == "stop" and running and self.controls:
                self.controls.stop()
                j["message"] = "stopping after the current step..."
            elif what in ("after_save", "after_save_off") and running and self.controls:
                self.controls.stop_after_save = what == "after_save"
                to = self.progress.cycle_to if self.progress is not None else None
                j["message"] = ((f"stops after saving cycle {to}" if to else "stops after the next save")
                                if what == "after_save" else "")
            elif what == "requeue" and j["status"] in ("stopped", "failed", "done"):
                j["status"] = "queued"
                j["message"] = ""
                j.pop("stop_at", None)   # Continue after the handoff: the rest of it, this time
                j.pop("handed_off", None)
                self.wake.set()
            elif what == "remove" and not running:
                self.removed.append((self.jobs.index(j), j))   # Undo puts it back where it was
                del self.removed[:-self.UNDO_KEEP]
                self.jobs.remove(j)
            elif what in ("up", "down") and not running:
                i = self.jobs.index(j)
                k = i - 1 if what == "up" else i + 1
                if 0 <= k < len(self.jobs):
                    self.jobs[i], self.jobs[k] = self.jobs[k], self.jobs[i]
            else:
                raise ValueError(f"can't {what} a {j['status']} job")
            self._save()

    def snapshot(self) -> list[dict]:
        with self.lock:
            out = []
            for j in self.jobs:
                d = {k: j[k] for k in ("id", "status", "source", "out", "created", "message",
                                       "estimate", "folder", "started", "finished")}
                if j.get("chain"):
                    d["chain"] = j["chain"]
                if j.get("stop_at"):
                    d["stop_at"] = j["stop_at"]
                if j.get("after"):   # a chain: the pass it runs on, by name (it may be gone)
                    prev = next((p for p in self.jobs if p["id"] == j["after"]), None)
                    d["after"] = {"id": j["after"], "at_cycle": j.get("at_cycle"),
                                  "name": ((prev["recipe"].get("name") or prev["recipe"].get("slug", "")) if prev else None)}
                d["name"] = j["recipe"].get("name") or ""
                d["slug"] = j["recipe"].get("slug", "")
                d["iterations"] = j["recipe"]["iterations"]
                if j is self.current and self.controls is not None:
                    d["stop_after_save"] = self.controls.stop_after_save
                if j is self.current and self.progress is not None:
                    p = self.progress
                    d["progress"] = {"fraction": p.fraction(), "eta": _fmt_secs(p.eta_seconds()),
                                     "frames_done": p.frames_done, "frames": p.frames_total,
                                     "batch": p.batch, "batches": p.batches, "cycle": p.cycle,
                                     "frame_cycles": p.frame_cycles, "images": p.images_saved,
                                     "stage_frames": p.stage_frames, "cycle_to": p.cycle_to, "at_cycle": p.at_cycle,
                                     "total_frame_cycles": p.frames_total * p.cycles,
                                     "elapsed": _fmt_secs(time.time() - p.started),
                                     "eta_seconds": p.eta_seconds(), "split": p.split, **_doing(p)}
                    if p.folder:
                        d["saves"] = saved_loops(Path(p.folder))
                elif j.get("started") and j.get("finished"):
                    try:
                        took = (_dt.datetime.fromisoformat(j["finished"]) -
                                _dt.datetime.fromisoformat(j["started"])).total_seconds()
                        d["took"] = _fmt_secs(took)
                    except ValueError:
                        pass
                out.append(d)
            return out

    def _next(self):
        with self.lock:
            if self.hold:
                return None
            for j in self.jobs:
                if j["status"] == "queued" and self._ready(j):
                    return j
        return None

    def _ready(self, j: dict) -> bool:
        """A pass in a chain runs once the pass before it is done: its source
        is then that pass's saved loop (the last, or the one at_cycle). Until
        then it waits, and says why."""
        if not j.get("after") or j.get("source"):
            return True
        prev = next((p for p in self.jobs if p["id"] == j["after"]), None)
        why = None
        if prev is None:
            why = "waits for the pass it runs on, which isn't in the queue any more (Undo brings it back)"
        elif prev["status"] != "done" and not (prev["status"] == "stopped" and prev.get("handed_off")):
            nm = prev["recipe"].get("name") or prev["recipe"].get("slug", "")
            why = (f"waits for {nm} to finish" if prev["status"] in ("queued", "running", "paused")
                   else f"waits for {nm}, which is {prev['status']}: Continue it, and this runs after")
        else:
            loops = saved_loops(Path(prev["folder"])) if prev.get("folder") else []
            want = j.get("at_cycle")
            pick = ([s for s in loops if s["cycle"] == want] if want else loops[-1:])
            if not pick or not pick[0]["count"]:
                why = (f"the pass it runs on saved nothing at cycle {want}" if want
                       else "the pass it runs on saved nothing")
            else:
                j["source"], j["message"] = pick[0]["dir"], ""
                j["chain"] = source_identity(Path(j["source"])).get("chain")
                self._save()
                return True
        if j["message"] != why:
            j["message"] = why
            self._save()
        return False

    def _worker(self):
        while True:
            job = self._next()
            if job is None:
                self.wake.wait(timeout=2)
                self.wake.clear()
                continue
            ctl, prog = Controls(), Progress()
            ctl.stop_at_cycle = job.get("stop_at")   # a chain's handoff: the next pass needs no more of it
            with self.lock:
                self.current, self.controls, self.progress = job, ctl, prog
                job["status"], job["started"], job["message"] = "running", _now(), ""
                self._save()
            book = self.app.logbook
            who = (job.get("recipe") or {}).get("slug") or job.get("slug") or "pass"
            book.add(f"pass started: {job['source']} -> {job['out']}", who)
            book.add("recipe: " + json.dumps(job["recipe"], separators=(",", ":")), who)

            def on_line(line, j=job, who=who):
                j["message"] = line.split("] ", 1)[-1]
                book.add(line, who)
            try:
                recipe = Recipe.from_dict(job["recipe"])
                sheets = self.app.sheet_setting()
                res = run_pass(recipe, Path(job["source"]), Path(job["out"]), models=self.app.models,
                               device=self.app.device, progress=prog, controls=ctl,
                               gpu_lock=self.app.gpu_lock, log=on_line,
                               step_sheets=sheets["step_sheets"], sheet_frames=sheets["sheet_frames"],
                               lossless_at={job["handoff"]} if job.get("handoff") else ())
                with self.lock:
                    job["folder"] = str(res.folder)
                    job["status"] = "stopped" if res.stopped else "done"
                    handoff = bool(res.stopped and ctl.stopped_at_save and job.get("stop_at") and not ctl.stop_after_save)
                    if handoff:
                        job["handed_off"] = True
                    job["message"] = (f"stopped at the handoff, after saving {ctl.stopped_at_save}: the next pass "
                                      "runs on it; Continue runs the rest of this one" if handoff else
                                      f"stopped after saving {ctl.stopped_at_save}, as asked; Continue runs the rest"
                                      if res.stopped and ctl.stopped_at_save else
                                      "stopped; requeue to continue" if res.stopped
                                      else f"done in {_fmt_secs(res.seconds)}")
                book.add(job["message"], who)
            except StopRequested:
                with self.lock:
                    job["status"], job["message"] = "stopped", "stopped; requeue to continue"
                book.add("stopped", who)
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    job["status"], job["message"] = "failed", f"{type(e).__name__}: {e}"
                book.add("FAILED: " + traceback.format_exc(), who)
                if not getattr(self.app, "tee", False):
                    traceback.print_exc()
            finally:
                with self.lock:
                    job["finished"] = _now()
                    self.current = self.controls = self.progress = None
                    self._save()
                self.app.remember_out(job["out"])
                self.app.ran()
                name = (job.get("recipe") or {}).get("name") or who
                self.app.notify(f"{name}: {job['status']}", job.get("message", ""),
                                job["status"] in ("failed", "stopped") and not ctl.stopped_at_save)


# ----------------------------------------------------------------- app
class App:
    LOOK_UP_SIZES = True   # download sizes from the hosts (tests turn it off: no network)
    NOTIFY_HERE = platform.system() == "Darwin"   # notifications on this computer (macOS)

    def __init__(self, state_dir: Path | None = None, device=None, presets_dir: Path | None = None):
        self.state_dir = Path(state_dir or REPO / "state")
        self.presets_dir = Path(presets_dir or REPO / "presets")
        self.models = ModelManager()
        self.logbook = Logbook(self.state_dir / "log.txt")
        self.tee = False  # set by serve(): terminal output also goes to the logbook
        self.device = device or pick_device()
        self.gpu_lock = threading.Lock()
        self.settings = JsonFile(self.state_dir / "settings.json", {"source": "", "out": "", "outs": []})
        self.session = JsonFile(self.state_dir / "session.json", {})   # the page as it was left (api_session)
        if self.device.type == "mps":
            print(cap_gpu_memory(4.0))
        try:
            THROTTLE.set(self.settings.read().get("reserve", "off"))
        except ValueError:
            pass
        self.queue = Queue(self, JsonFile(self.state_dir / "queue.json", []))
        self._probe_cache: dict = {}
        self.estimates: dict = {}
        self._est_lock = threading.Lock()
        self.tries: dict = {}
        self.exports: dict = {}   # copies of saved loops going out (api_results_export)
        self._try_lock = threading.Lock()
        self.downloads: dict = {}
        self._dl_queue: list = []          # group downloads, one after another
        self._dl_lock = threading.Lock()
        self.sizes = JsonFile(self.state_dir / "download_sizes.json", {})   # url -> bytes, looked up once
        self._sizing = False
        self.checks = JsonFile(self.state_dir / "checks.json", {"state": "never", "rows": []})
        self._check_lock = threading.Lock()
        self.speed = {"state": "idle", "lines": [], "code": None, "proc": None}
        self._speed_lock = threading.Lock()
        self.matte_job: MatteJob | None = None
        self._matte_lock = threading.Lock()
        self.convert_job = None            # convert.ConvertJob
        self._convert_lock = threading.Lock()
        self.restart = {"state": "idle", "message": "", "boot": BOOT_ID}
        self._restart_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self.exec_new = _exec_self   # replaced in tests
        self.port: int | None = None   # set by serve()
        self.started_head = git_head()   # the code this process runs: Update restarts only for other code
        self._run_gen = 0                # counts finished runs, for release_memory_when_idle

    # ---------------------------------------------------------- helpers
    def remember_out(self, out: str):
        s = self.settings.read()
        outs = [o for o in s.get("outs", []) if o != out]
        s["outs"] = [out] + outs[:19]
        self.settings.write(s)

    def allowed_roots(self) -> list[Path]:
        s = self.settings.read()
        roots = {Path(o) for o in s.get("outs", []) if o}
        roots |= {Path(j["out"]) for j in self.queue.jobs}
        roots |= {Path(x) for x in s.get("exports", []) if x}   # where saved loops were exported to
        roots.add(self.state_dir / "try")           # quick tries
        return [r.expanduser().resolve() for r in roots]

    def source_info(self, path: str) -> dict:
        p = Path(path).expanduser()
        if not p.is_dir():
            raise ValueError("not a folder")
        key = (str(p), p.stat().st_mtime)
        if key not in self._probe_cache:
            frames = list_frames(p)
            if not frames:
                raise ValueError("no PNG, JPEG or WebP frames in this folder")
            w, h, icc = probe(frames[0])
            ident = source_identity(p)
            self._probe_cache[key] = {"path": str(p), "frames": len(frames), "width": w, "height": h,
                                      "profile": bool(icc), "first": frames[0].name, "last": frames[-1].name,
                                      "label": ident["label"], "chained": "chained_from" in ident,
                                      "chain": ident.get("chain"),
                                      "alpha": load_alpha(frames[0]) is not None}
        return self._probe_cache[key]

    # ---------------------------------------------------------- api
    def api_models(self, _q):
        self.models.refresh_dropins()
        rows = []
        for v in sorted(self.models.catalog.values(), key=lambda v: (v.family, v.id)):
            manual = next((f["manual"] for f in v.files if "manual" in f), None)
            rows.append({"id": v.id, "family": v.family, "label": v.label, "scale": v.scale,
                         "description": v.description, "downloaded": self.models.is_downloaded(v.id),
                         "bytes": self.models.disk_bytes(v.id), "manual": manual,
                         "download": self.downloads.get(v.id), "added": v.added,
                         "download_bytes": None if self.models.is_downloaded(v.id) else self.download_bytes(v.id)})
        from .compress import available, takes_quality, webp_filter_ok
        if self.LOOK_UP_SIZES and not self._sizing and any(r["download_bytes"] is None and not r["downloaded"] and not r["manual"]
                                    for r in rows):
            self._sizing = True
            threading.Thread(target=self._look_up_sizes, daemon=True, name="sizes").start()
        return {"models": rows, "device": str(self.device), "weights": str(self.models.weights_dir),
                "setup_warning": self.setup_warning(), "sizing": self._sizing,
                "compress": list(available()), "compress_quality": [f for f in available() if takes_quality(f)],
                "webp_filter": webp_filter_ok()}

    # ---------------------------------------------------------- models tab
    def _busy(self) -> str | None:
        if self.queue.current is not None:
            return "a pass is running"
        if any(t["status"] in ("waiting", "running") for t in self.tries.values()):
            return "a quick try is running"
        if any(e["status"] in ("waiting", "running") for e in self.estimates.values()):
            return "an estimate is running"
        if self.speed["state"] == "running":
            return "the speed tests are running"
        return None

    # ------------------------------------------------------------- memory between runs
    IDLE_RELEASE = 90.0   # seconds with nothing running before memory is handed back

    def ran(self) -> None:
        """A pass, quick try or estimate has finished: once nothing has run
        for IDLE_RELEASE seconds, hand memory back (release_memory). Not at
        once: quick tries one after another keep their models loaded."""
        self._run_gen += 1
        t = threading.Timer(self.IDLE_RELEASE, self.release_memory_when_idle, args=(self._run_gen,))
        t.daemon = True
        t.start()

    def _idle(self) -> bool:
        if self._busy() is not None:
            return False
        with self.queue.lock:
            return self.queue.hold or not any(j["status"] == "queued" for j in self.queue.jobs)

    def release_memory_when_idle(self, gen: int | None = None) -> bool:
        if (gen is not None and gen != self._run_gen) or not self._idle():
            return False
        self.release_memory()
        return True

    def release_memory(self) -> None:
        """Unload every model, forget the resize kernels' cached matrices,
        collect garbage and hand PyTorch's cached GPU memory back to macOS:
        most of what a restart frees, without one."""
        import gc
        from . import kernels
        before = _gpu_bytes(self.device)
        n = self.models.unload_all()
        kernels.forget()
        gc.collect()
        try:
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        after = _gpu_bytes(self.device)
        trim_terminal_log(self.state_dir / "gui-terminal.txt")
        self.logbook.add(f"nothing running: {n} model{'' if n == 1 else 's'} unloaded and memory handed back"
                         + (f" (GPU {before / 1024 ** 3:.1f} -> {after / 1024 ** 3:.1f} GB)" if before is not None else ""),
                         "gui")

    def clean_exit(self) -> None:
        """faceloop is quitting or restarting on purpose: not a crash next
        time (see last_exit), and no Neural Engine preparation left behind."""
        from .models import coreml
        coreml.shutdown()
        (self.state_dir / RUNNING).unlink(missing_ok=True)

    # ------------------------------------------------------------- update + restart
    def api_update_status(self, _q):
        return {**self.restart, "unpushed": self._unpushed()}

    def _unpushed(self) -> int:
        """Commits here that GitHub doesn't have yet (a patch applied but not
        pushed); 0 when that can't be told."""
        if not (REPO / ".git").exists():
            return 0
        try:
            r = _run(["git", "-C", str(REPO), "rev-list", "--count", "@{upstream}..HEAD"],
                     capture_output=True, text=True, timeout=10)
            return int(r.stdout.strip()) if r.returncode == 0 else 0
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0

    def api_update(self, body):
        """Fetch the latest code from GitHub (git pull --ff-only), check that it
        starts, stop a running pass at a resume point, then restart the server
        in place. The stopped pass is queued again and continues after the
        restart. Nothing is restarted if any step before that fails."""
        with self._restart_lock:
            if self.restart["state"] not in ("idle", "failed", "done"):
                raise ValueError("already updating")
            if any(d.get("status") == "running" for d in self.downloads.values()):
                raise ValueError("a model is downloading; try again when it's done")
            self.restart.update(state="updating", message="fetching the latest code...", same=False)
        pull = body.get("pull", True)
        threading.Thread(target=self._update_work, args=(pull, None, bool(body.get("force"))), daemon=True).start()
        return dict(self.restart)

    def api_patch(self, body):
        """Apply a patch file (from git format-patch) the way the terminal
        would: pull the latest code, git am the patch, push it to GitHub if
        git can, then check, stop at a resume point and restart as Update
        does. A patch that is already in, or doesn't apply, changes nothing."""
        text = body.get("text") or ""
        if not text.strip() or "\ndiff --git " not in "\n" + text:
            raise ValueError("that isn't a patch file (git format-patch makes them)")
        if len(text) > 50_000_000:
            raise ValueError("that patch is too big")
        with self._restart_lock:
            if self.restart["state"] not in ("idle", "failed", "done"):
                raise ValueError("already updating")
            if any(d.get("status") == "running" for d in self.downloads.values()):
                raise ValueError("a model is downloading; try again when it's done")
            if not (REPO / ".git").exists():
                raise ValueError("this folder isn't a git checkout, so patches can't be applied here")
            self.restart.update(state="updating", message=f"applying {body.get('name') or 'the patch'}...", same=False)
        threading.Thread(target=self._update_work, args=(True, text), daemon=True).start()
        return dict(self.restart)

    def _park(self, why: str):
        """Stop a running pass at its next resume point and queue it again, so
        it continues when faceloop next runs; stop quick tries. Nothing new
        starts after this."""
        q = self.queue
        with q.lock:
            q.hold = True
            job, ctl = q.current, q.controls
            if job is not None and ctl is not None:
                ctl.stop()
                job["message"] = f"stopping after the current step, to {why}..."
        if job is not None:
            self._restart_step("stopping", "waiting for the running pass to reach a resume point...")
            while q.current is job:
                time.sleep(0.5)
            with q.lock:
                if job["status"] == "stopped":
                    job["status"], job["message"] = "queued", f"continues after the {why}"
                q._save()
        for t in list(self.tries.values()):
            if t.get("controls") is not None:
                t["controls"].stop()

    def api_quit(self, body):
        """Quit faceloop cleanly (e.g. over ssh): a running pass stops at its
        next resume point and stays queued, so it continues next time."""
        with self._restart_lock:
            if self.restart["state"] not in ("idle", "failed", "done"):
                raise ValueError("busy updating; try again when that's done")
            self.restart.update(state="stopping", message="quitting...")

        def work():
            try:
                self._park("quit")
                self._restart_step("quitting", "faceloop quits; queued and stopped passes will be there next time")
                time.sleep(0.3)
            finally:
                self.clean_exit()
                os._exit(0)
        threading.Thread(target=work, daemon=True).start()
        return dict(self.restart)

    def _apply_patch(self, run, text: str) -> bool:
        """git am the patch (already pulled up to date). True if a commit was
        added; False if it was in already. Raises, with nothing changed, if
        it doesn't apply."""
        import tempfile
        if (REPO / ".git" / "rebase-apply").exists():
            raise RuntimeError("a patch applied in Terminal is half done; run 'git am --abort' there first")
        dirty = [ln for ln in run("status", "--porcelain", "--untracked-files=no").stdout.splitlines() if ln.strip()]
        if dirty:
            raise RuntimeError("there are uncommitted changes in the faceloop folder, so nothing was applied:\n"
                               + "\n".join(dirty[:20]))
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as f:
            f.write(text)
            path = f.name
        try:
            if run("apply", "--check", "--reverse", path).returncode == 0:
                return False
            r = run("am", "--3way", path)
            if r.returncode:
                run("am", "--abort")
                raise RuntimeError("the patch doesn't apply, so nothing was changed:\n"
                                   + (r.stderr or r.stdout).strip()[-3000:])
            return True
        finally:
            os.unlink(path)

    def _restart_step(self, state: str, message: str):
        self.restart.update(state=state, message=message)
        self.logbook.add(message, "update")

    def _update_work(self, pull: bool, patch: str | None = None, force: bool = False):
        try:
            git = (REPO / ".git").exists() and pull
            changed: list[str] = []
            if git:
                def run(*cmd):
                    return _run(["git", "-C", str(REPO), *cmd], capture_output=True, text=True, timeout=120)
                old = run("rev-parse", "HEAD").stdout.strip()
                r = run("pull", "--ff-only")
                if r.returncode:
                    raise RuntimeError("git pull didn't work, so nothing was restarted:\n" + (r.stderr or r.stdout).strip())
                if patch is not None:
                    pulled = run("rev-parse", "HEAD").stdout.strip()
                    if not self._apply_patch(run, patch):
                        if pulled == old:
                            self._restart_step("done", "that patch is in already; nothing to do")
                            return
                        self._restart_step("updating", "that patch is in already (pulled newer code)")
                    else:
                        self._restart_step("updating", "applied: " + run("log", "-1", "--format=%h %s").stdout.strip())
                        p = _run(["git", "-C", str(REPO), "push"], capture_output=True, text=True, timeout=180,
                                 env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})   # no login prompt to hang on
                        if p.returncode:
                            self._restart_step("updating", "applied but not pushed to GitHub (push it from Terminal: "
                                               "git push):\n" + (p.stderr or p.stdout).strip()[-1500:])
                        else:
                            self._restart_step("updating", "pushed to GitHub")
                new = run("rev-parse", "HEAD").stdout.strip()
                if new == self.started_head and not force:
                    with self._restart_lock:
                        self.restart.update(same=True)
                    self._restart_step("done", f"already up to date, and that's the code running now ({new[:7]}), "
                                       "so nothing restarts")
                    return
                if new == old:
                    self._restart_step("updating", f"already up to date; restarting to load the code changed since "
                                       f"faceloop started ({(self.started_head or '?')[:7]} -> {new[:7]})")
                else:
                    changed = run("diff", "--name-only", old, new).stdout.split()
                    log = run("log", "--format=%h %s", f"{old}..{new}").stdout.strip()
                    self._restart_step("updating", f"updated {old[:7]} -> {new[:7]}:\n{log}")
            else:
                self._restart_step("updating", "restarting without updating" if not pull else
                                   "this folder isn't a git checkout; restarting without updating")
            if "requirements.txt" in changed:
                self._restart_step("updating", "requirements changed; installing...")
                r = _run([__import__("sys").executable, "-m", "pip", "install", "-q", "-r",
                                    str(REPO / "requirements.txt")], capture_output=True, text=True, timeout=1800)
                if r.returncode:
                    raise RuntimeError("installing the requirements failed, so nothing was restarted:\n"
                                       + (r.stderr or r.stdout).strip()[-3000:])
            r = _run([__import__("sys").executable, "-c", "import faceloop.gui, faceloop.engine, faceloop.recipe"],
                               cwd=str(REPO), capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise RuntimeError("the new code doesn't start, so this one keeps running "
                                   "(the new files are on disk):\n" + (r.stderr or r.stdout).strip()[-3000:])
            if pull:   # an update or a patch: no other copy keeps running the old code
                self.stop_others()
            self._park("restart")
            self._restart_step("restarting", "restarting...")
            time.sleep(0.3)  # let the status reach the page
            self.clean_exit()
            self.exec_new()
        except Exception as e:  # noqa: BLE001
            with self.queue.lock:
                self.queue.hold = False
            self.queue.wake.set()
            self._restart_step("failed", str(e))

    def stop_others(self, only: set[int] | None = None, grace: float = 120, term_wait: float = 10) -> list[str]:
        """Stop every other faceloop GUI on this machine (other ports, other
        folders, ones left behind), all at once."""
        others = other_instances(only)
        if not others:
            return []
        self._restart_step("updating", f"stopping {len(others)} other faceloop "
                           f"instance{'s' if len(others) > 1 else ''} (port{'s' if len(others) > 1 else ''} "
                           f"{', '.join(str(p) for _, p in others)}); a running pass stops at a resume point...")
        out: list[str] = []
        ts = [threading.Thread(target=lambda pp=pp: out.append(stop_instance(*pp, own_port=self.port, grace=grace,
                                                                                 term_wait=term_wait)), daemon=True)
              for pp in others]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self._restart_step("updating", "other instances: " + "; ".join(sorted(out)))
        return out

    def api_model_download(self, body):
        mid = body["id"]
        info = self.models.catalog.get(mid)
        if info is None:
            raise KeyError("unknown model")
        if not any("url" in f for f in info.files):
            raise ValueError("this model's weights aren't downloadable here; see its description")
        d = self.downloads.get(mid)
        if d and d["status"] in ("running", "queued"):
            return d
        d = self.downloads[mid] = {"status": "running", "got": 0, "total": 0, "file": "", "error": None}
        threading.Thread(target=self._download_one, args=(mid, d), daemon=True, name=f"download-{mid}").start()
        return d

    def _download_one(self, mid: str, d: dict):
        d["status"] = "running"
        done_files: dict = {}

        def progress(_mid, path, got, total):
            done_files[path] = (got, total)
            d["got"] = sum(g for g, _ in done_files.values())
            d["total"] = sum(t for _, t in done_files.values())
            d["file"] = path

        def work():
            try:
                self.models.download(mid, progress=progress)
                d["status"] = "done"
                self.logbook.add(f"downloaded {mid}", "models")
            except Exception as e:  # noqa: BLE001
                d["status"], d["error"] = "failed", f"{type(e).__name__}: {e}"
                self.logbook.add(f"download of {mid} FAILED: {e}", "models")
        work()

    def api_model_download_many(self, body):
        """Several models (a group on the Models tab), one after another."""
        ids = [m for m in body["ids"] if m in self.models.catalog and not self.models.is_downloaded(m)
               and any("url" in f for f in self.models.catalog[m].files)]
        with self._dl_lock:
            for mid in ids:
                d = self.downloads.get(mid)
                if d and d["status"] in ("running", "queued"):
                    continue
                self.downloads[mid] = {"status": "queued", "got": 0, "total": 0, "file": "", "error": None}
                self._dl_queue.append(mid)
            start = bool(self._dl_queue) and not any(t.name == "download-group" for t in threading.enumerate())
        if start:
            threading.Thread(target=self._download_group, daemon=True, name="download-group").start()
        return {"queued": ids}

    def _download_group(self):
        while True:
            with self._dl_lock:
                if not self._dl_queue:
                    return
                mid = self._dl_queue.pop(0)
            d = self.downloads.get(mid)
            if d is not None and d["status"] == "queued":
                self._download_one(mid, d)

    # ---------------------------------------------------------- download sizes
    def download_bytes(self, mid: str):
        """Bytes still to download for a model (None while not looked up yet)."""
        known = self.sizes.read()
        total = 0
        for f in self.models.catalog[mid].files:
            if "url" not in f or (self.models.weights_dir / f["path"]).exists():
                continue
            b = known.get(f["url"])
            if not b:
                return None
            total += b
        return total

    def _look_up_sizes(self):
        """Each model file's size from its host (HEAD, or the first byte), once."""
        import urllib.request
        try:
            urls = {f["url"] for v in self.models.catalog.values() for f in v.files if "url" in f}
            for u in sorted(urls - set(self.sizes.read())):
                size = None
                for how in ("HEAD", "RANGE"):
                    try:
                        req = urllib.request.Request(u, method="HEAD" if how == "HEAD" else "GET",
                                                     headers={"User-Agent": "faceloop",
                                                              **({"Range": "bytes=0-0"} if how == "RANGE" else {})})
                        with urllib.request.urlopen(req, timeout=20) as r:
                            if how == "HEAD":
                                size = int(r.headers.get("Content-Length") or 0) or None
                            else:
                                cr = r.headers.get("Content-Range") or ""
                                size = int(cr.rsplit("/", 1)[1]) if "/" in cr and cr.rsplit("/", 1)[1].isdigit() else None
                    except Exception:  # noqa: BLE001
                        size = None
                    if size and size > 1000:
                        break
                    size = None
                if size:
                    known = self.sizes.read()
                    known[u] = size
                    self.sizes.write(known)
        finally:
            self._sizing = False

    # ---------------------------------------------------------- check setup
    def api_check_start(self, _body):
        busy = self._busy()
        if busy:
            raise ValueError(f"{busy}; check the setup when it's finished")
        with self._check_lock:
            if self.checks.read().get("state") == "running" and getattr(self, "_checking", False):
                return self.checks.read()
            self._checking = True
            self.checks.write({"state": "running", "rows": [], "when": time.strftime("%Y-%m-%d %H:%M")})

        def work():
            from .checks import run_checks
            rows = []

            def say(r):
                rows.append(r)
                self.checks.write({"state": "running", "rows": rows, "when": time.strftime("%Y-%m-%d %H:%M")})
            try:
                run_checks(self.device, self.models, say)
                state = "done"
            except Exception as e:  # noqa: BLE001
                rows.append({"name": "the checks themselves", "status": "fail", "detail": f"{type(e).__name__}: {e}",
                             "fix": "see the log"})
                state = "done"
            self.checks.write({"state": state, "rows": rows, "when": time.strftime("%Y-%m-%d %H:%M")})
            bad = [r["name"] for r in rows if r["status"] == "fail"]
            self.logbook.add("setup check: " + ("all ok" if not bad else "FAILED " + ", ".join(bad)), "models")
            self._checking = False
        threading.Thread(target=work, daemon=True, name="check-setup").start()
        return self.checks.read()

    def api_check_status(self, _q):
        c = self.checks.read()
        if c.get("state") == "running" and not getattr(self, "_checking", False):
            c = {**c, "state": "stopped"}   # faceloop restarted during it
        return c

    def setup_warning(self) -> str | None:
        """For the header: the GPU isn't in use, or the last check failed."""
        from .checks import gpu_problem
        why = gpu_problem(self.device)
        if why:
            return why
        c = self.checks.read()
        bad = [r["name"] for r in c.get("rows", []) if r["status"] == "fail"]
        if c.get("state") == "done" and bad:
            return "the last setup check failed: " + ", ".join(bad)
        return None

    # ---------------------------------------------------------- speed tests
    def api_speedtest_start(self, _body):
        busy = self._busy()
        if busy:
            raise ValueError(f"{busy}; run the speed tests when it's finished (they need the whole machine)")
        import sys
        with self._speed_lock:
            if self.speed["state"] == "running":
                return self.speed_status()
            with self.queue.lock:
                self.queue.hold = True   # no pass starts while timing
            log = self.state_dir / "speedtest-gui.log"
            env = {**os.environ, "FACELOOP_WEIGHTS": str(self.models.weights_dir), "PYTHONUNBUFFERED": "1"}
            try:
                log.parent.mkdir(parents=True, exist_ok=True)
                out = open(log, "w")
                proc = subprocess.Popen([sys.executable, "-m", "faceloop", "speedtest", "--configure"], cwd=str(REPO),
                                        env=env, stdout=out, stderr=subprocess.STDOUT)
            except Exception:
                with self.queue.lock:
                    self.queue.hold = False
                self.queue.wake.set()
                raise
            self.speed = {"state": "running", "lines": [], "code": None, "proc": proc, "log": log,
                          "started": time.time()}
            self.logbook.add("speed tests started (the queue waits until they finish)", "models")

        def wait():
            code = proc.wait()
            out.close()
            with self._speed_lock:
                self.speed.update(state="done" if code == 0 else ("stopped" if self.speed.get("cancel") else "failed"),
                                  code=code, proc=None)
            with self.queue.lock:
                self.queue.hold = False
            self.queue.wake.set()
            self.logbook.add(f"speed tests {self.speed['state']}", "models")
        threading.Thread(target=wait, daemon=True, name="speedtest").start()
        return self.speed_status()

    def speed_status(self) -> dict:
        sp = self.speed
        lines = []
        if sp.get("log"):
            try:
                lines = Path(sp["log"]).read_text(errors="replace").splitlines()[-12:]
            except OSError:
                pass
        return {"state": sp["state"], "code": sp.get("code"), "lines": lines,
                "seconds": round(time.time() - sp["started"]) if sp.get("started") else 0}

    def api_speedtest_status(self, _q):
        return self.speed_status()

    def api_speedtest_cancel(self, _body):
        with self._speed_lock:
            p = self.speed.get("proc")
            if p is not None:
                self.speed["cancel"] = True
                p.terminate()
        return self.speed_status()

    def api_model_delete(self, body):
        mid = body["id"]
        if mid not in self.models.catalog:
            raise KeyError("unknown model")
        busy = self._busy()
        if busy:
            raise ValueError(f"{busy}; delete when it's finished")
        gone = self.models.delete(mid, self.discard)
        self.downloads.pop(mid, None)
        self.logbook.add(f"deleted {mid}: {', '.join(gone) or 'nothing to remove'}", "models")
        return {"removed": gone}

    def _engine_files(self) -> list[Path]:
        w = self.models.weights_dir
        return [w / "coreml" / "engines.json", w / "irn" / "coreml" / "engines.json"]

    def _engine_model(self, key: str) -> str:
        """Model id of a remembered engine choice (IRN's are keyed by file name)."""
        head = key.split("|", 1)[0].split(":", 1)[0]
        for v in self.models.catalog.values():
            if v.family == "irn" and v.args.get("file") == head:
                return v.id
        return head

    def api_model_engines(self, _q):
        rows = []
        for f in self._engine_files():
            try:
                data = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for key, name in data.items():
                parts = key.split("|")
                size = next((p for p in parts if re.fullmatch(r"\d+x\d+", p)), "")
                what = parts[1] if len(parts) > 1 and parts[1] in ("down", "up") else ""
                rows.append({"model": self._engine_model(key), "size": size,
                             "direction": {"down": "shrink", "up": "enlarge"}.get(what, ""),
                             "engine": {"torch": "PyTorch (GPU)"}.get(name, "Neural Engine" if "ne" in name else name)})
        rows.sort(key=lambda r: (r["model"], r["direction"], r["size"]))
        conv = 0
        for root in self._coreml_roots():
            if root.exists():
                conv += sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        from .models import coreml
        nets = [n for root in self._coreml_roots() for n in coreml.networks(root)]
        old = time.time() - self.UNUSED_DAYS * 86400
        unused = [n for n in nets if n["used"] < old and not n["crashed"]]
        return {"choices": rows, "converted_bytes": conv, "networks": len(nets),
                "unused_days": self.UNUSED_DAYS, "unused": len(unused), "unused_bytes": sum(n["bytes"] for n in unused),
                "crashed": [n["what"] for n in nets if n["crashed"]], "preparing": coreml.busy()}

    UNUSED_DAYS = 30

    def _coreml_roots(self) -> list[Path]:
        return [self.models.weights_dir / "coreml", self.models.weights_dir / "irn" / "coreml"]

    def api_model_engines_clear_unused(self, body):
        """Delete converted networks not loaded for `days` days (UNUSED_DAYS):
        each is converted again if a pass needs it again. Choices stay."""
        from .models import coreml
        busy = self._busy()
        if busy:
            raise ValueError(f"{busy}; clear them when it's finished")
        days = float(body.get("days") or self.UNUSED_DAYS)
        old = time.time() - days * 86400
        n = freed = 0
        for root in self._coreml_roots():
            for net in coreml.networks(root):
                if net["used"] < old and not net["crashed"]:
                    coreml.remove(net["path"])
                    n, freed = n + 1, freed + net["bytes"]
        self.logbook.add(f"converted networks unused for {days:g} days deleted: {n}, {freed / 1024 ** 3:.2f} GB", "models")
        return {"removed": n, "bytes": freed}

    def api_model_engines_try_again(self, _body):
        """Forget that faceloop died preparing networks for the Neural Engine
        (models.coreml: those stay on the GPU till then): tried again when next needed."""
        from .models import coreml
        n = 0
        for root in self._coreml_roots():
            for net in coreml.networks(root):
                if net["crashed"]:
                    coreml.try_again(net["path"])
                    n += 1
        self.logbook.add(f"networks faceloop died preparing for the Neural Engine: {n} will be tried again", "models")
        return {"cleared": n}

    def api_model_engines_reset(self, body):
        """Forget engine choices (one model's, or all with "all": true, which
        also removes the converted networks); they're tested again when next used."""
        import shutil
        busy = self._busy()
        if busy:
            raise ValueError(f"{busy}; reset when it's finished")
        mid = body.get("id")
        n = 0
        for f in self._engine_files():
            try:
                data = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            keep = {k: v for k, v in data.items() if not body.get("all") and self._engine_model(k) != mid}
            n += len(data) - len(keep)
            f.write_text(json.dumps(keep, indent=1, sort_keys=True))
        if body.get("all"):
            for root in self._coreml_roots():
                if root.exists():
                    for p in root.iterdir():
                        if p.name != "engines.json":
                            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        for m in ([mid] if mid else list(self.models.catalog)):
            self.models.forget(m)
        self.logbook.add(f"engine choices reset ({'all' if body.get('all') else mid}): {n} forgotten", "models")
        return {"forgotten": n}

    def api_settings(self, _q):
        return {**self.settings.read(), **self.sheet_setting(), "session": self.session.read(), "notify_here": self.NOTIFY_HERE}

    SESSION_KEYS = ("build", "tab", "try_frames", "try_cycles", "try_id", "chain", "try_chain_to")

    def api_session(self, body):
        """The page as it was left, so closing it (or a restart, or another
        device) loses nothing: the recipe being edited, the open tab, the
        quick try's settings and the last try. Kept in state/session.json."""
        b = body.get("build")
        if b is not None and not (isinstance(b, dict) and {"cycles", "pattern"} <= set(b)):
            raise ValueError("not a recipe")
        with self._session_lock:
            s = self.session.read()
            s.update({k: body[k] for k in self.SESSION_KEYS if k in body})
            s["saved"] = time.time()
            self.session.write(s)
        return {"ok": True}

    def api_pick_folder(self, body):
        if platform.system() != "Darwin":
            raise ValueError("the folder picker needs macOS; type the path instead")
        prompt = (body or {}).get("prompt", "Choose a folder").replace('"', "")
        r = _run(["osascript", "-e", f'POSIX path of (choose folder with prompt "{prompt}")'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return {"path": None}
        return {"path": r.stdout.strip().rstrip("/")}

    def api_dirs(self, q):
        """The folders in a folder of this Mac, for the page's own folder
        browser (which works from other devices too, where Finder can't)."""
        raw = (q.get("path", [""])[0] or "").strip()
        d = Path(raw or "~").expanduser()
        if not d.is_absolute():
            raise ValueError("type a whole path (starting with / or ~)")
        d = d.resolve()
        if q.get("exact") and not d.is_dir():
            raise ValueError(f"{d} isn't a folder")
        while not d.is_dir() and d != d.parent:   # a typo or a folder that went: its nearest existing parent
            d = d.parent
        try:
            names = [e.name for e in os.scandir(d) if not e.name.startswith(".") and e.is_dir()]
        except OSError as e:
            from .imageio import blocked_text
            raise ValueError(blocked_text(d, e) if isinstance(e, PermissionError) else f"can't read {d}: {e.strerror or e}")
        names.sort(key=lambda n: _natural_key(Path(n)))
        places = [str(Path.home())]
        vols = Path("/Volumes")
        if vols.is_dir():
            places += [str(v) for v in sorted(vols.iterdir()) if v.is_dir() and not v.name.startswith(".")]
        places.append("/")
        from .imageio import FolderBlocked, protected_place
        try:
            n_frames = len(list_frames(d))
        except FolderBlocked:
            n_frames = 0
        where = protected_place(d) if platform.system() == "Darwin" else None
        return {"path": str(d), "parent": str(d.parent) if d != d.parent else None, "dirs": names[:2000],
                "more": max(0, len(names) - 2000), "frames": n_frames, "places": places,
                "finder": platform.system() == "Darwin",
                "protected": (f"in {where}: macOS may not let a pass read it (when faceloop runs from Terminal "
                              "or over SSH); a folder outside Desktop, Documents, Downloads and iCloud Drive "
                              "always works") if where else None}

    # ---------------------------------------------------------- mattes
    @staticmethod
    def _matte_clean(body) -> tuple[int, int]:
        c = body.get("clean")
        return (int(c[0]), int(c[1])) if isinstance(c, list) and len(c) == 2 else MATTE_CLEAN

    @staticmethod
    def _matte_number(body) -> int | None:
        if body.get("number") is False:
            return None
        n = body.get("number_from")
        return MATTE_NUMBER_FROM if n in (None, "") else int(n)

    def _matte_plan(self, body) -> dict:
        return matte_plan(body.get("matte", ""), body.get("parent", ""),
                          body.get("keep_suffix") or "float", body.get("cut_suffix") or "face",
                          self._matte_clean(body), self._matte_number(body), body.get("dest") or None)

    MATTE_KEYS = ("matte", "parent", "keep_suffix", "cut_suffix", "format", "effort", "quality", "clean", "number", "number_from",
                  "recover", "skip_done", "test", "dest")
    MATTE_DESTS = 3   # destinations remembered for the menu

    def api_matte_check(self, body):
        """What a run would make, and whatever stops it (counts, sizes)."""
        s = self.settings.read()
        dests = [d for d in (s.get("matte") or {}).get("dests") or [] if isinstance(d, str)]
        s["matte"] = {k: body[k] for k in self.MATTE_KEYS if k in body}
        p = None
        try:
            p = self._matte_plan(body)
        finally:
            if p and body.get("dest"):   # the last few destinations that checked out, newest first
                dests = [p["dest"]] + [d for d in dests if d != p["dest"]]
            s["matte"]["dests"] = dests[:self.MATTE_DESTS]
            self.settings.write(s)
        p["dests"] = s["matte"]["dests"]
        return p

    def api_matte_recheck(self, body):
        """Only the folders named (those that didn't match) again."""
        rels = body.get("folders") or []
        if not isinstance(rels, list) or not all(isinstance(r, str) for r in rels):
            raise ValueError("folders must be a list of folder names")
        return matte_recheck(body.get("matte", ""), body.get("parent", ""), rels,
                             body.get("keep_suffix") or "float", body.get("cut_suffix") or "face",
                             self._matte_clean(body), self._matte_number(body), body.get("dest") or None)

    def api_matte_start(self, body):
        with self._matte_lock:
            if self.matte_job and self.matte_job.state == "running":
                raise ValueError("a matte run is going already; stop it first")
            p = self._matte_plan(body)
            self.matte_job = MatteJob(p, fmt=body.get("format", "webp95"), recover=bool(body.get("recover")),
                                      effort=int(body.get("effort", 1)), quality=int(body.get("quality") or 90),
                                      skip_done=body.get("skip_done", True), test=int(body.get("test") or 0),
                                      log=lambda m: self.logbook.add(m, "mattes")).start()
            return self.matte_job.status()

    # ---------------------------------------------------------- convert a folder
    CONVERT_KEYS = ("src", "kind", "quality", "scale", "scaler", "overwrite", "full_chroma")

    def _convert_plan(self, body) -> dict:
        from . import convert
        return convert.plan(body.get("src", ""), body.get("kind", "sbs"), body.get("quality"), body.get("scale", 100),
                            full_chroma=bool(body.get("full_chroma")), scaler=body.get("scaler") or "best")

    def api_convert_check(self, body):
        """What converting the folder would do (frames, size on disk, where
        to); the settings are remembered for next time."""
        s = self.settings.read()
        s["convert"] = {k: body[k] for k in self.CONVERT_KEYS if k in body}
        self.settings.write(s)
        return self._convert_plan(body)

    def api_convert_preview(self, body):
        """The folder's middle frame as it is and converted at a few
        qualities (as data: URLs), with each one's size and what the whole
        folder would come to."""
        import base64
        from . import convert
        p = self._convert_plan(body)
        qs = sorted({int(q) for q in (body.get("qualities") or (70, 80, 90)) if 1 <= int(q) <= 100})[:5]
        frame = Path(p["middle"])
        mime = {"jpg": "image/jpeg", "webp": "image/webp"}
        orig = frame.read_bytes()
        omime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}[frame.suffix.lower()]
        tries = convert.preview(str(frame), p["kind"], qs, p["scale"], p["full_chroma"], p["scaler"])
        per = p["bytes"] / p["frames"]   # the folder's average frame, to scale each try to the whole folder
        return {**p, "frame": str(frame.relative_to(p["src"])),
                "original": {"bytes": len(orig), "data": f"data:{omime};base64," + base64.b64encode(orig).decode()},
                "tries": [{"quality": t["quality"], "bytes": t["bytes"],
                           "folder_bytes": round(t["bytes"] / max(1, len(orig)) * per * p["frames"]),
                           "data": f"data:{mime[convert.EXT[p['kind']]]};base64," + base64.b64encode(t["data"]).decode()}
                          for t in tries]}

    def api_convert_start(self, body):
        from .convert import ConvertJob
        with self._convert_lock:
            if self.convert_job and self.convert_job.state == "running":
                raise ValueError("a conversion is going already; stop it first")
            self.convert_job = ConvertJob(self._convert_plan(body), overwrite=bool(body.get("overwrite")),
                                          log=lambda m: self.logbook.add(m, "convert")).start()
            return self.convert_job.status()

    def api_convert_status(self, _q):
        st = self.convert_job.status() if self.convert_job else {"state": "idle"}
        return {**st, "saved": self.settings.read().get("convert") or {}}

    def api_convert_cancel(self, _body):
        if self.convert_job:
            self.convert_job.cancel()
        return {"ok": True}

    def api_matte_status(self, _q):
        return self.matte_job.status() if self.matte_job else {"state": "idle"}

    def api_matte_cancel(self, _body):
        if self.matte_job:
            self.matte_job.cancel()
        return {"ok": True}

    def api_source(self, body):
        info = self.source_info(body["path"])
        s = self.settings.read()
        s["source"] = info["path"]
        self.settings.write(s)
        return info

    def api_preview(self, body):
        out = {"ok": True, "errors": []}
        try:
            r = Recipe.from_dict(body["recipe"])
            r.validate(self.models.known_ids())
        except (RecipeError, KeyError, TypeError, ValueError) as e:
            return {"ok": False, "errors": [str(e)]}
        try:   # the folder as the pass will name it: with the source's alpha kept, it says so
            src = self.settings.read().get("source")
            r.alpha_kept = bool(src) and r.alpha == "keep" and self.source_info(src)["alpha"]
        except (OSError, ValueError):
            pass
        gan = self.models.gan_ids()
        out.update({"slug": r.slug(gan), "code": r.code(), "ident": r.ident(), "folder": r.folder_name(gan),
                    "gan": r.uses_gan(gan), "saves": r.save_points(),
                    "save_part": save_stem("", r.name, r.short_label())})   # <source>_<this>_c0025
        if body.get("preset"):   # changed since loading this preset: its name and what changed (Build: settleName)
            try:
                from .recipe import change_tag
                pre = json.loads((self.presets_dir / (_safe_name(body["preset"]) + ".json")).read_text(encoding="utf-8"))
                tag = change_tag(pre, body["recipe"])
                out["altered_name"] = f"{_safe_name(body['preset'])}-{tag}" if tag else None
            except (OSError, ValueError, RecipeError, KeyError, TypeError):
                pass
        missing = sorted(m for m in r.model_ids() if not self.models.is_downloaded(m))
        irn_missing = [m for m in missing if m.startswith("irn-")]
        other = [m for m in missing if not m.startswith("irn-")]
        if other:
            out["ok"] = False
            out["errors"].append("models not downloaded: " + ", ".join(other))
        for m in irn_missing:
            out["ok"] = False
            fn = self.models.catalog[m].args["file"]
            out["errors"].append(f"{m} weights missing: download {fn} from the authors' "
                                 f"Google Drive (link in README) and put it in {self.models.weights_dir / 'irn'}")
        src = body.get("source")
        if src:
            try:
                info = self.source_info(src)
                from .engine import placement

                def engine_of(st, w, h, ow=None, oh=None):
                    try:
                        return placement(self.models, self.device, r.precision, st, w, h, ow, oh)
                    except Exception:  # noqa: BLE001  (only a note for the GUI)
                        return None
                p = plan_sizes(r, Size(info["width"], info["height"]), self.models, engine_of)
                out["sizes"] = {"loop": [p["loop"].width, p["loop"].height], "lead_in": p["lead_in"],
                                "cycles": p["cycles"], "finish": p["finish"], "cycle_starts": p["cycle_starts"], "cycle_later": p["cycle_later"],
                                "cycle_auto": p["cycle_auto"], "saved": p["saved"],
                                "src": [info["width"], info["height"]]}
                try:
                    from .engine import check_pattern
                    check_pattern(r, Size(info["width"], info["height"]), self.models)
                except RecipeError as e:
                    out["ok"] = False
                    out["errors"].append(str(e))
                out["source"] = {**info, "label": self.label_in(src, body.get("out"))}
                cp = self.continues(r, src, body.get("out"))
                if cp:
                    out["continues"] = cp
                if body.get("out"):
                    d = drive_space(body["out"])
                    if d:
                        wb = work_bytes(r, Size(info["width"], info["height"]), info["frames"], self.models)
                        out["space"] = {"work": wb, "free": d["free"], "drive": d["drive"],
                                        "short": wb * WORK_MARGIN > d["free"]}
            except ValueError as e:
                out["errors"].append(f"source: {e}")
        return out

    def label_in(self, src: str, out: str | None) -> str:
        """The source's folder name in that output folder (engine.place_source)."""
        from .engine import place_source
        ident = source_identity(Path(src).expanduser())
        return place_source(ident, Path(out).expanduser())["label"] if out else ident["label"]

    def continues(self, r: Recipe, src: str, out: str | None) -> dict | None:
        """This recipe's finished pass in the output folder, if there is one (engine.continue_point)."""
        if not out:
            return None
        try:
            from .engine import continue_point
            folder = Path(out).expanduser() / self.label_in(src, out) / r.folder_name(self.models.gan_ids())
            if not (folder / ".done.json").exists():
                return None
            return continue_point(folder, r, [p.name for p in list_frames(Path(src).expanduser())])
        except Exception:  # noqa: BLE001  (only a note)
            return None

    ESTIMATE_LIMIT = 90.0  # seconds; an estimate is cancelled after this

    def api_estimate_start(self, body):
        if self.speed["state"] == "running":
            raise ValueError("the speed tests are running; try again when they finish (Models tab)")
        """Start an estimate in the background; poll /api/estimate/status."""
        from .__main__ import EstimateCancelled, bench
        r = Recipe.from_dict(body["recipe"])
        r.validate(self.models.known_ids())
        src = Path(body["source"]).expanduser()
        self.source_info(str(src))
        chain = []   # the passes after it ({recipe, at_cycle, stop_prev}): each timed at the size it gets
        for k, c in enumerate(body.get("chain") or [], 2):
            try:
                rc = Recipe.from_dict(c["recipe"])
                rc.validate(self.models.known_ids())
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"pass {k} of the chain: {e}") from None
            chain.append((rc, c))
        eid = uuid.uuid4().hex[:8]
        est = {"id": eid, "status": "waiting", "progress": "waiting for the GPU (a running pass finishes its cycle)",
               "result": None, "error": None, "cancel": False, "started": time.time()}
        with self._est_lock:
            for e in self.estimates.values():  # only one at a time: cancel older ones
                e["cancel"] = True
            self.estimates[eid] = est

        from .models.irn import SETUP
        from .models import engines as _eng

        def setup_s():   # choosing and converting engines (IRN and the steps count in SETUP, models in theirs)
            return SETUP["seconds"] + _eng.SETUP["seconds"]
        clock = {"from": None, "setup0": 0.0}

        def stop():
            # the limit counts from getting the GPU (not the wait for a running
            # pass's cycle), and one-off setup doesn't count
            if est["cancel"]:
                return True
            if clock["from"] is None:
                return False
            if time.time() - clock["from"] - (setup_s() - clock["setup0"]) > self.ESTIMATE_LIMIT:
                est["error"] = (f"the estimate took longer than {int(self.ESTIMATE_LIMIT)} s and was stopped; "
                                "this pass is very slow per cycle. You can still queue it without an estimate.")
                return True
            return est["cancel"]

        book = self.logbook
        book.add(f"estimate started: {src}", "estimate")
        book.add("recipe: " + json.dumps(body["recipe"], separators=(",", ":")), "estimate")

        def work():
            try:
                with self.gpu_lock:
                    clock["from"], clock["setup0"] = time.time(), setup_s()
                    if stop():
                        raise EstimateCancelled()
                    est["status"] = "running"
                    res = bench(r, src, device=self.device, models=self.models, should_stop=stop,
                                budget=30.0, on_progress=lambda m: est.__setitem__("progress", m))
                cp = self.continues(r, str(src), body.get("out"))
                if cp and cp.get("from"):   # a longer run of a finished pass: only the new cycles and saves
                    k = cp["from"]
                    pf = res["sec_per_frame_finish"] + (res.get("sec_per_frame_write") or 0)
                    pc = res["sec_per_frame_cycle"]
                    new_saves = len([p for p in r.save_points() if p > k])
                    whole = pc * r.iterations + pf * res["saves"] + (res.get("sec_per_frame_lead") or 0)
                    part = pc * (r.iterations - k) + pf * new_saves
                    if whole > 0:
                        res["est_seconds"] *= part / whole
                    res["est_bytes"] *= new_saves / max(1, res["saves"])
                    res["saves"] = new_saves
                    res.setdefault("notes", []).append(
                        f"continues the finished pass from c{k:04d}: only cycles {k + 1}–{r.iterations} run")
                f = THROTTLE.fraction  # the estimate runs at full speed; a reserve slows the run
                if f:
                    res["est_seconds"] /= (1.0 - f)
                    res["reserve_note"] = f"includes the {int(f * 100)}% left for the Mac"
                try:
                    info = self.source_info(str(src))
                    res["work_bytes"] = work_bytes(r, Size(info["width"], info["height"]), info["frames"], self.models)
                except Exception:  # noqa: BLE001  (only notes)
                    info = None
                passes = [(r, res)]
                for k, (rc, c) in enumerate(chain, 2):   # each later pass, on frames the size the one before saves
                    size = _wh(passes[-1][1].get("saved_size") or passes[-1][1]["size"])
                    if c.get("stop_prev") and c.get("at_cycle"):   # the one before stops where this takes over
                        _upto(*passes[-1], c["at_cycle"])
                    with self.gpu_lock:
                        clock["from"], clock["setup0"] = time.time(), setup_s()
                        if stop():
                            raise EstimateCancelled()
                        rk = bench(rc, src, device=self.device, models=self.models, should_stop=stop, budget=30.0,
                                   as_size=size, on_progress=lambda m, k=k: est.__setitem__(
                                       "progress", f"pass {k} of {len(chain) + 1}: {m}"))
                    if f:
                        rk["est_seconds"] /= (1.0 - f)
                    try:
                        rk["work_bytes"] = work_bytes(rc, Size(*size), rk["frames"], self.models)
                    except Exception:  # noqa: BLE001
                        rk["work_bytes"] = 0
                    passes.append((rc, rk))
                for _r, x in passes:
                    x["est_text"] = _fmt_secs(x["est_seconds"])
                    x["disk_text"] = _fmt_gb(x["est_bytes"])
                if chain:
                    res["chain"] = [{"name": rx.name or rx.slug(), "est_text": x["est_text"], "est_seconds": x["est_seconds"],
                                     "disk_text": x["disk_text"], "est_bytes": x["est_bytes"], "size": x["size"],
                                     "saved_size": x.get("saved_size"), "loop": x["loop"], "saves": x["saves"],
                                     "work_bytes": x.get("work_bytes", 0), **({"stops_at": x["stops_at"]} if x.get("stops_at") else {})}
                                    for rx, x in passes]
                    res["total_seconds"] = sum(x["est_seconds"] for _r, x in passes)
                    res["total_bytes"] = sum(x["est_bytes"] for _r, x in passes)
                    res["total_text"], res["total_disk_text"] = _fmt_secs(res["total_seconds"]), _fmt_gb(res["total_bytes"])
                try:
                    if body.get("out") and info is not None:
                        sp = [g for g in self.queue_space({"out": body["out"], "bytes": res.get("total_bytes", res["est_bytes"]),
                                                            "work": max(x.get("work_bytes", 0) for _r, x in passes)})
                              if g["dev"] == (drive_space(body["out"]) or {}).get("dev")]
                        if sp:
                            res["space"] = sp[0]
                except Exception:  # noqa: BLE001  (only notes)
                    pass
                est["result"], est["status"] = res, "done"
                book.add(f"estimate: source {res['size']}, loop {res['loop']}, {res['sec_per_frame_cycle'] * 1000:.1f} ms "
                         f"per frame per cycle{' (pass average)' if res.get('later_cycles') else ''}, finish {res['sec_per_frame_finish'] * 1000:.1f} ms, batches of "
                         f"{res['batch_size']} (chunks of {res['chunk']}), models in {res['precision']}: pass "
                         f"{res['est_text']}, disk {res['disk_text']}, saved at {res.get('saved_size', '')}",
                         "estimate")
                for k, x in enumerate(res.get("chain", [])[1:], 2):
                    book.add(f"  then pass {k} ({x['name']}), on frames at {x['size']}: {x['est_text']}, disk {x['disk_text']}"
                             + (f" (stopping at cycle {x['stops_at']})" if x.get("stops_at") else ""), "estimate")
                if res.get("chain"):
                    book.add(f"  the whole chain: {res['total_text']}, disk {res['total_disk_text']}", "estimate")
                for n in res.get("notes", []):
                    book.add(n, "estimate")
                for st in res.get("steps", []):
                    book.add(f"  {st.get('where', '')} {st.get('step', '')}: {st.get('ms', 0):.2f} ms/frame",
                             "estimate")
            except EstimateCancelled:
                est["status"] = "failed" if est["error"] else "cancelled"
                book.add(est["error"] or "cancelled", "estimate")
            except Exception as e:  # noqa: BLE001
                est["status"], est["error"] = "failed", f"{type(e).__name__}: {e}"
                book.add("FAILED: " + traceback.format_exc(), "estimate")
                if not self.tee:
                    traceback.print_exc()
            finally:
                try:
                    if self.device.type == "mps":
                        torch.mps.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                self.ran()

        threading.Thread(target=work, daemon=True).start()
        return {"id": eid}

    # ---------------------------------------------------------- results housekeeping
    def _pass_folder(self, folder: str) -> Path:
        """A pass folder inside one of the output folders (it has a recipe.json)."""
        p = Path(folder).expanduser().resolve()
        roots = [r for r in self.allowed_roots() if p.is_relative_to(r) and p != r]
        if not roots or not (p / "recipe.json").is_file():
            raise ValueError("not a pass folder")
        return p

    def api_results_note(self, body):
        p = self._pass_folder(body["folder"])
        cur = _read_notes(p)
        if "star" in body:
            cur["star"] = bool(body["star"])
        if "note" in body:
            cur["note"] = str(body["note"])[:2000]
        tmp = p / ".notes.json.tmp"
        tmp.write_text(json.dumps(cur), encoding="utf-8")
        os.replace(tmp, p / "notes.json")
        return cur

    def api_results_size(self, q):
        p = self._pass_folder(q.get("folder", [""])[0])
        total = files = 0
        for dirpath, _dirs, names in os.walk(p):
            for n in names:
                try:
                    total += os.stat(os.path.join(dirpath, n)).st_size
                    files += 1
                except OSError:
                    pass
        return {"bytes": total, "files": files}

    def use_trash(self) -> bool:
        """Settings: deleted things go to the Trash (default) or are deleted straight away."""
        return self.settings.read().get("trash", True) is not False

    @property
    def _discarded(self) -> str:
        return "moved to the Trash" if self.use_trash() else "deleted"

    def discard(self, paths) -> None:
        """Delete files or folders the way the setting says."""
        from .retain import delete_now, to_trash
        (to_trash if self.use_trash() else delete_now)(paths)

    def notify(self, title: str, text: str, problem: bool = False) -> None:
        """A macOS notification on the Mac running faceloop (works with no page
        open; the page's own browser notification only while one is). Settings:
        notify (default on), notify_sound (default on)."""
        s = self.settings.read()
        if s.get("notify", True) is False or not self.NOTIFY_HERE:
            return
        q = lambda t: '"' + str(t)[:200].replace("\\", "\\\\").replace('"', '\\"') + '"'
        script = f"display notification {q(text)} with title \"faceloop\" subtitle {q(title)}"
        if s.get("notify_sound", True) is not False:
            script += f" sound name {q('Basso' if problem else 'Glass')}"
        self.run_notifier(["osascript", "-e", script])

    @staticmethod
    def run_notifier(cmd: list[str]) -> None:   # replaced in tests
        threading.Thread(target=lambda: subprocess.run(cmd, capture_output=True, timeout=20, check=False),
                         daemon=True).start()

    def api_notify_setting(self, body):
        s = self.settings.read()
        for k in ("notify", "notify_sound"):
            if k in body:
                s[k] = bool(body[k])
        self.settings.write(s)
        if body.get("test"):
            self.notify("test", "this is how a finished pass will look")
        return {k: s.get(k, True) is not False for k in ("notify", "notify_sound")}

    def api_delete_setting(self, body):
        s = self.settings.read()
        s["trash"] = bool(body["trash"])
        self.settings.write(s)
        return {"trash": s["trash"]}

    def sheet_setting(self) -> dict:
        """The contact sheets passes make: the progression sheet's sample
        frames (2..5), and whether the step-by-step sheets are made too."""
        s = self.settings.read()
        try:
            k = min(5, max(2, int(s.get("sheet_frames", 3))))
        except (TypeError, ValueError):
            k = 3
        return {"sheet_frames": k, "step_sheets": s.get("step_sheets") is True}

    def api_sheets_setting(self, body):
        s = self.settings.read()
        if "sheet_frames" in body:
            s["sheet_frames"] = min(5, max(2, int(body["sheet_frames"])))
        if "step_sheets" in body:
            s["step_sheets"] = bool(body["step_sheets"])
        self.settings.write(s)
        return self.sheet_setting()

    def api_results_sheets(self, body):
        """Make a pass's contact sheets again from the captures it keeps
        (after the sheet layout changed)."""
        from .contact import rebuild
        p = self._pass_folder(body["folder"])
        if not (p / ".contact").is_dir():
            raise ValueError("this pass no longer has what its sheets were made from")
        if self.queue.current and self.queue.progress and self.queue.progress.folder \
                and Path(self.queue.progress.folder).resolve() == p:
            raise ValueError("that pass is running; its sheets are made as it saves")
        info = json.loads((p / "recipe.json").read_text(encoding="utf-8"))
        made = rebuild(p, Recipe.from_dict(_saved_recipe(info), migrate=False))
        return {"sheets": len(made)}

    def api_results_keep_plan(self, q):
        """What Delete can keep of a pass (recipe, sheets, a few frames) and
        what it would move to the Trash, with sizes."""
        from .retain import plan
        return plan(self._pass_folder(q.get("folder", [""])[0]))

    def api_results_delete(self, body):
        """Move a pass to the Trash, and take its catalog.csv row out (not
        while it runs). With "keep": only its saved frames go; the recipe,
        notes, log, drift, contact sheets and a few example frames stay."""
        from .retain import trim
        p = self._pass_folder(body["folder"])
        for j in self.queue.jobs:
            if j.get("status") in ("running", "paused") and (
                    (self.queue.progress and self.queue.progress.folder and
                     Path(self.queue.progress.folder).resolve() == p) or
                    (j.get("folder") and Path(j["folder"]).resolve() == p)):
                raise ValueError("that pass is running; stop it first")
        if body.get("keep"):
            done = trim(p, self.discard)
            self.logbook.add(f"slimmed pass {p}: {len(done['trash'])} folders {self._discarded} "
                             f"({done['trash_bytes'] / 1e9:.2f} GB), kept the recipe, sheets and "
                             f"{len(done['examples'])} example frames", "results")
            return {"ok": True, "kept": True, "freed": done["trash_bytes"]}
        root = next(r for r in self.allowed_roots() if p.is_relative_to(r) and p != r)
        cat = root / "catalog.csv"
        if cat.exists():
            from .engine import CATALOG_FIELDS
            with open(cat, newline="", encoding="utf-8") as f:
                every = list(csv.DictReader(f))
            rows = [r for r in every if (root / r.get("folder", "")).resolve() != p]
            mine = [r for r in every if r not in rows]
            if mine:   # goes with the folder: Put Back from the Trash brings the pass back whole
                (p / CATALOG_ROW).write_text(json.dumps(mine[-1], indent=1), encoding="utf-8")
            tmp = cat.with_suffix(".csv.tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=CATALOG_FIELDS)
                wr.writeheader()
                wr.writerows(rows)
            os.replace(tmp, cat)
        self.discard([p])
        try:
            p.parent.rmdir()          # the source's folder, if this was its last pass
        except OSError:
            pass
        self.logbook.add(f"pass {p} {self._discarded}", "results")
        return {"ok": True}

    def api_reveal(self, body):
        """Show a file or folder in the Finder."""
        p = Path(body["path"]).expanduser().resolve()
        if not any(p.is_relative_to(r) for r in self.allowed_roots()) or not p.exists():
            raise ValueError("not in an output folder")
        if platform.system() != "Darwin":
            raise ValueError(f"Show in Finder needs macOS; it's here: {p}")
        _run(["open", "-R", str(p)], check=False)
        return {"ok": True}

    # ---------------------------------------------------------- viewing
    TRY_KEEP = 6          # quick-try folders kept in state/try/

    def api_frames(self, q):
        """The image files in a saved loop folder, in frame order."""
        d = Path(q.get("dir", [""])[0]).expanduser()
        if not d.is_dir() or not any(d.resolve().is_relative_to(r) for r in self.allowed_roots()):
            raise ValueError("not a folder of saved frames")
        names = [p.name for p in list_frames(d)]
        return {"dir": str(d), "frames": names}

    def api_try_start(self, body):
        if self.speed["state"] == "running":
            raise ValueError("the speed tests are running; try again when they finish (Models tab)")
        """Run the recipe on a few frames for a few cycles, in the background,
        saving a handful of cycles to look at (state/try/<id>/)."""
        # a chain: the passes after this one, each on the output of the one
        # before; chain_to: how many of them the try goes through. Each pass
        # runs to the cycle the next one takes over at (at_cycle, or its last);
        # the last one tried runs the cycles asked for, at most its own.
        chain = list(body.get("chain") or [])[:max(0, int(body.get("chain_to", 0)))]
        recs = [dict(body["recipe"])] + [dict(c["recipe"]) for c in chain]
        for i, rec in enumerate(recs):
            try:
                Recipe.from_dict(rec).validate(self.models.known_ids())
            except RecipeError as e:
                raise RecipeError(f"pass {i + 1} of the chain: {e}" if i else str(e)) from None
        src = Path(body["source"]).expanduser()
        info = self.source_info(str(src))
        k = max(1, min(32, int(body.get("frames", 6))))
        runs = []
        for i, rec in enumerate(recs):
            own = int(rec.get("iterations", 1))
            if i < len(recs) - 1:
                n = chain[i].get("at_cycle") or own   # where the next pass takes over
            else:
                n = int(body.get("cycles", own) or own)
            n = max(1, min(1000, own, int(n)))        # never more than the pass itself runs
            rec["iterations"] = n
            rec["save_every"] = max(1, n // 4)          # about four snapshots across the cycles
            runs.append(Recipe.from_dict(rec))
        r = runs[0]
        cycles = r.iterations
        frames = list_frames(src)
        start = max(0, min(len(frames) - k, int(body.get("start", (len(frames) - k) // 2))))
        tid = uuid.uuid4().hex[:8]
        tdir = self.state_dir / "try" / tid
        (tdir / "src").mkdir(parents=True)
        for f in frames[start:start + k]:          # consecutive frames, so video steps see neighbours
            try:
                os.symlink(f.resolve(), tdir / "src" / f.name)
            except OSError:
                import shutil
                shutil.copy2(f, tdir / "src" / f.name)
        ctl, prog = Controls(), Progress()
        t = {"id": tid, "status": "waiting", "progress": prog, "controls": ctl, "error": None,
             "folder": None, "frames": [f.name for f in frames[start:start + k]], "cycles": cycles,
             "started": time.time(), "source": info["path"],
             "stages": [{"name": x.name or x.slug()[:40], "cycles": x.iterations, "format": x.output.get("format", "webp"),
                         "folder": None} for x in runs]}
        with self._try_lock:
            for old in self.tries.values():               # one at a time
                old["controls"].stop()
            self.tries[tid] = t
        self._prune_tries()
        book = self.logbook
        book.add(f"quick try {tid}: {k} frames from {src.name} (from {frames[start].name}), {cycles} cycles"
                 + (f", then {len(runs) - 1} more pass{'es' if len(runs) > 2 else ''} of the chain" if len(runs) > 1 else ""), "try")

        def work():
            try:
                t["status"] = "running"
                here = tdir / "src"
                for i, rr in enumerate(runs):
                    if i:
                        t["progress"] = Progress()
                        t["cycles"], t["stage"] = rr.iterations, i
                    res = run_pass(rr, here, tdir / f"out{i}" if i else tdir / "out", models=self.models,
                                   device=self.device, progress=t["progress"], controls=ctl, gpu_lock=self.gpu_lock,
                                   contact=False, log=lambda line: book.add(line, "try"),
                                   lossless_at={rr.iterations} if i < len(runs) - 1 else ())
                    t["stages"][i]["folder"] = str(res.folder)
                    if not i:
                        t["folder"] = str(res.folder)
                    if res.stopped:
                        break
                    loops = saved_loops(res.folder)
                    if not loops:
                        break
                    here = Path(loops[-1]["dir"])
                t["status"] = "stopped" if res.stopped else "done"
            except StopRequested:
                t["status"] = "stopped"
            except Exception as e:  # noqa: BLE001
                t["status"], t["error"] = "failed", f"{type(e).__name__}: {e}"
                book.add("FAILED: " + traceback.format_exc(), "try")
            finally:
                t["seconds"] = round(time.time() - t["started"], 1)
                self.ran()
        threading.Thread(target=work, daemon=True, name=f"try-{tid}").start()
        return {"id": tid}

    def _prune_tries(self):
        import shutil
        root = self.state_dir / "try"
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
        for d in dirs[:-self.TRY_KEEP]:
            if d.name not in self.tries or self.tries[d.name]["status"] not in ("waiting", "running"):
                shutil.rmtree(d, ignore_errors=True)
                self.tries.pop(d.name, None)

    def api_try_status(self, q):
        t = self.tries.get(q.get("id", [""])[0])
        if t is None:
            raise KeyError("no such try")
        p = t["progress"]
        folder = t["folder"] or (p.folder if not t.get("stage") else None) or None
        stages = []
        for i, s in enumerate(t.get("stages") or []):
            f = s["folder"] or (p.folder if i == t.get("stage", 0) else None)
            stages.append({k2: s[k2] for k2 in ("name", "cycles", "format")} | {"saves": saved_loops(Path(f)) if f else []})
            if f and i:
                folder = f   # the drift of the last pass that has saved something
        return {"id": t["id"], "status": t["status"], "error": t["error"], "fraction": p.fraction(),
                "cycle": p.cycle, "cycle_to": p.cycle_to, "cycles": t["cycles"], "frames": t["frames"],
                "stopping": t["status"] in ("waiting", "running") and t["controls"].stop_requested,
                **_doing(p),
                "seconds": t.get("seconds", round(time.time() - t["started"], 1)),
                "saves": saved_loops(Path(folder)) if folder else [],
                "drift": drift_read(Path(folder)) if folder else {},
                "before": str(self.state_dir / "try" / t["id"] / "src"),   # the frames as they were
                "stages": stages, "stage": t.get("stage", 0)}

    def api_results_export(self, body):
        """Copy one saved loop of a pass out, under a name you choose: into
        <dest>/<name>/, its frames as they are or renamed <name>_0001 ...,
        with faceloop.json beside them (what made them: the recipe, its code,
        where its frames came from). In the background; /api/results/export_status."""
        import shutil
        folder = self._pass_folder(body["folder"])
        info = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        cycle = int(body["cycle"])
        sdir = save_dirs(folder).get(cycle)
        if sdir is None:
            raise ValueError(f"this pass has no saved loop at cycle {cycle}")
        name = _safe_name(body.get("name", "")).replace(" ", "_")
        if not name:
            raise ValueError("give the export a name")
        dest = Path(body["dest"]).expanduser()
        if not dest.is_dir():
            raise ValueError("choose a folder to export to")
        to = dest / name
        if to.exists() and any(to.iterdir()):
            raise ValueError(f"{to} already has files in it: choose another name")
        files = sorted(p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("."))
        rename = body.get("frames") == "rename"
        s = self.settings.read()
        s["exports"] = list(dict.fromkeys([str(dest)] + s.get("exports", [])))[:20]
        self.settings.write(s)
        job = {"id": uuid.uuid4().hex[:8], "to": str(to), "done": 0, "total": len(files), "status": "running", "error": None}
        self.exports[job["id"]] = job

        def work():
            try:
                to.mkdir(parents=True, exist_ok=True)
                for i, f in enumerate(files, 1):
                    shutil.copy2(f, to / (f"{name}_{i:04d}{f.suffix}" if rename else f.name))
                    job["done"] = i
                (to / "faceloop.json").write_text(json.dumps({
                    "exported": _now(), "name": name, "cycle": cycle, "from": str(sdir),
                    "made_by": {"name": info.get("name", ""), "code": info.get("code", ""), "slug": info.get("slug", "")},
                    "lineage": lineage(info.get("source") or {}),
                    "frames": ({"renamed_from": [f.name for f in files]} if rename else "names as saved"),
                    "recipe": _saved_recipe(info)}, indent=1), encoding="utf-8")
                job["status"] = "done"
            except Exception as e:  # noqa: BLE001
                job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
        threading.Thread(target=work, daemon=True, name=f"export-{job['id']}").start()
        return job

    def api_results_export_status(self, q):
        j = self.exports.get(q.get("id", [""])[0])
        if j is None:
            raise KeyError("no such export")
        return j

    def api_try_cancel(self, body):
        t = self.tries.get(body.get("id", ""))
        if t is not None:
            t["controls"].stop()
        return {"ok": True}

    def api_log(self, q):
        """?since=<byte offset>: only what was added after it (the whole log
        when the offset is 0 or the log was trimmed or cleared since)."""
        now = time.time()
        if now - getattr(self, "_env_at", 0) > 30:  # git and sysctl calls: not every refresh
            self._env, self._env_at = environment(), now
        if "since" in q:
            text, size, reset = self.logbook.since(int(q["since"][0] or 0))
            return {"env": self._env, "text": text, "size": size, "reset": reset}
        last = int(q.get("lines", ["0"])[0] or 0) or None
        return {"env": self._env, "text": self.logbook.text(last)}

    def api_log_clear(self, body):
        self.logbook.clear()
        self.logbook.add("log cleared")
        return {"ok": True}

    def api_estimate_status(self, q):
        eid = q.get("id", [""])[0]
        e = self.estimates.get(eid)
        if e is None:
            raise KeyError("no such estimate")
        return {k: e[k] for k in ("id", "status", "progress", "result", "error")} | \
            {"elapsed": round(time.time() - e["started"], 1)}

    def api_estimate_cancel(self, body):
        e = self.estimates.get(body.get("id", ""))
        if e is not None:
            e["cancel"] = True
        return {"ok": True}

    def api_queue(self, _q):
        return {"jobs": self.queue.snapshot(), "device": str(self.device), "throttle": THROTTLE.describe(),
                "space": self.queue_space()}

    def queue_space(self, extra: dict | None = None) -> list[dict]:
        """Disk the passes still to run need, per drive, against what's free:
        the saved loops still to write (those with an estimate) add up; the
        frames kept between save points are deleted after each pass, so only the
        biggest counts. extra: one more pass ({out, bytes, work})."""
        drives: dict = {}
        pending = []
        with self.queue.lock:
            for j in self.queue.jobs:
                if j["status"] not in ("queued", "running", "paused"):
                    continue
                est = j.get("estimate") or {}
                saved = float(est.get("bytes") or 0)
                work = float(j.get("work_bytes") or est.get("work") or 0)
                if j is self.queue.current and self.queue.progress is not None:
                    p = self.queue.progress
                    saved *= max(0.0, 1.0 - p.fraction())
                    if p.folder:   # already on disk: free space has gone down by that much
                        work = max(0.0, work - _bytes_in(Path(p.folder) / ".work"))
                pending.append((j["out"], saved, work, bool(est.get("bytes"))))
        if extra:
            pending.append((extra["out"], float(extra.get("bytes") or 0), float(extra.get("work") or 0), True))
        for out, saved, work, known in pending:
            d = drive_space(out)
            if d is None:
                continue
            g = drives.setdefault(d["dev"], {"dev": d["dev"], "drive": d["drive"], "free": d["free"], "saved": 0.0, "work": 0.0,
                                             "passes": 0, "unknown": 0})
            g["saved"] += saved
            g["work"] = max(g["work"], work)
            g["passes"] += 1
            g["unknown"] += 0 if known else 1
        out = []
        for g in drives.values():
            g["need"] = g["saved"] + g["work"] * WORK_MARGIN
            g["short"] = g["need"] > g["free"]
            out.append(g)
        return out

    def api_throttle(self, body):
        THROTTLE.set(body["level"])
        s = self.settings.read()
        s["reserve"] = body["level"]
        self.settings.write(s)
        return THROTTLE.describe()

    def api_queue_add(self, body):
        src = str(Path(body["source"]).expanduser())
        out = str(Path(body["out"]).expanduser())
        self.source_info(src)
        chain = body.get("chain") or []   # [{recipe, at_cycle, stop_prev}]: each runs on the output of the one before
        for k, c in enumerate(chain, 2):
            try:
                Recipe.from_dict(c["recipe"])
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"pass {k} of the chain: {e}") from None
        prev_r = Recipe.from_dict(body["recipe"])
        for k, c in enumerate(chain, 2):
            at = c.get("at_cycle")
            if at is not None and (not isinstance(at, int) or at not in prev_r.save_points()):
                raise ValueError(f"pass {k} of the chain runs on cycle {at} of the pass before it, which "
                                 f"doesn't save there (it saves at {', '.join(map(str, prev_r.save_points()[:12]))}"
                                 f"{'…' if len(prev_r.save_points()) > 12 else ''})")
            prev_r = Recipe.from_dict(c["recipe"])
        Path(out).mkdir(parents=True, exist_ok=True)
        s = self.settings.read()
        s["source"], s["out"] = src, out
        self.settings.write(s)
        self.remember_out(out)
        stops = [c.get("at_cycle") if c.get("stop_prev") else None for c in chain] + [None]   # each pass's handoff
        rs = [Recipe.from_dict(body["recipe"])] + [Recipe.from_dict(c["recipe"]) for c in chain]
        hands = [c.get("at_cycle") or rs[k].iterations for k, c in enumerate(chain)] + [None]   # saved losslessly
        job = self.queue.add(body["recipe"], src, out, body.get("estimate"), stop_at=stops[0], handoff=hands[0])
        try:
            info = self.source_info(src)
            job["work_bytes"] = work_bytes(Recipe.from_dict(body["recipe"]), Size(info["width"], info["height"]),
                                           info["frames"], self.models)
            self.queue._save()
        except Exception:  # noqa: BLE001  (only for the space note)
            pass
        prev = job
        for k, c in enumerate(chain, 1):
            est = c.get("estimate") if isinstance(c.get("estimate"), dict) else None   # its share of the chain's estimate
            prev = self.queue.add(c["recipe"], "", out, est, after=prev["id"], at_cycle=c.get("at_cycle"),
                                  stop_at=stops[k], handoff=hands[k])
        return job

    def api_queue_action(self, body):
        if body["action"] == "undo_remove":
            self.queue.undo_remove(body["id"])
        else:
            self.queue.action(body["id"], body["action"])
        return {"ok": True}

    def api_presets(self, _q):
        """Names, plus what each one makes (ident) so pages can say which
        recipes are already saved as a preset."""
        from .recipe import recipe_differences
        self.presets_dir.mkdir(exist_ok=True)
        names, info, raw = [], {}, {}
        for p in sorted(self.presets_dir.glob("*.json")):
            names.append(p.stem)
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                r = Recipe.from_dict(d)
                info[p.stem] = {"ident": r.ident(), "iterations": r.iterations, "save_every": r.save_every}
                raw[p.stem] = {k: v for k, v in d.items() if k != "name"}   # each is named after its preset: not a difference
            except Exception:
                info[p.stem] = {"ident": None}
        # the nearest other preset (fewest differences that change the pixels),
        # so near-copies saved under other names show up
        for n in raw:
            best = None
            for m in raw:
                if m == n:
                    continue
                try:
                    diffs = recipe_differences(raw[n], raw[m])
                except Exception:
                    continue
                key = (sum(d["pixels"] for d in diffs), len(diffs))
                if best is None or key < best[0]:
                    best = (key, m)
            if best is not None:
                info[n]["closest"] = {"name": best[1], "pixels": best[0][0], "all": best[0][1]}
        return {"presets": names, "info": info}

    def api_preset_compare(self, body):
        """What differs between two presets (recipe.recipe_differences)."""
        from .recipe import recipe_differences
        a, b = ({k2: v for k2, v in json.loads((self.presets_dir / (_safe_name(body[k]) + ".json")).read_text(encoding="utf-8")).items()
                 if k2 != "name"} for k in ("a", "b"))   # names: the presets' own, not a difference
        return {"differences": recipe_differences(a, b)}

    def api_preset_load(self, body):
        """A preset's recipe, named after the preset: its name is what the
        pass folders and saved loops are called (a preset saved or renamed
        before this kept the name it was first made with)."""
        name = _safe_name(body["name"])
        rec = json.loads((self.presets_dir / (name + ".json")).read_text())
        rec["name"] = name
        return rec

    def api_preset_save(self, body):
        """mode "new" (the default) only makes a preset that doesn't exist yet;
        "replace" only overwrites one that does: saving can't overwrite a
        preset by accident, and replacing is always asked for by name."""
        Recipe.from_dict(body["recipe"])  # must be valid
        name = _safe_name(body["name"])
        if not name:
            raise ValueError("give the preset a name")
        mode = body.get("mode", "new")
        exists = (self.presets_dir / f"{name}.json").exists()
        if mode == "new" and exists:
            raise ValueError(f"there's already a preset called \"{name}\": pick another name (to change it, use Replace in Manage presets)")
        if mode == "replace" and not exists:
            raise ValueError(f"there's no preset called \"{name}\" to replace")
        if mode not in ("new", "replace"):
            raise ValueError(f"unknown save mode {mode!r}")
        self.presets_dir.mkdir(exist_ok=True)
        rec = {k: v for k, v in body["recipe"].items() if k not in ("code", "slug", "version")}
        rec["name"] = name   # the preset's name is its recipe's name (folders, saved loops)
        (self.presets_dir / f"{name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return {"name": name}

    def api_preset_rename(self, body):
        old, new = _safe_name(body["name"]), _safe_name(body["to"])
        src, dst = self.presets_dir / f"{old}.json", self.presets_dir / f"{new}.json"
        if not new:
            raise ValueError("give the preset a name")
        if not src.exists():
            raise ValueError(f"there's no preset called \"{old}\"")
        if new != old and dst.exists():
            raise ValueError(f"there's already a preset called \"{new}\"")
        rec = json.loads(src.read_text(encoding="utf-8"))
        rec["name"] = new
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        os.replace(tmp, dst)
        if dst != src:
            src.unlink()
        return {"name": new}

    def api_preset_delete(self, body):
        self.discard([self.presets_dir / (_safe_name(body["name"]) + ".json")])
        return {"ok": True}

    def api_recipe_from_folder(self, body):
        """The recipe a finished pass was made with, from a folder picked
        anywhere: the pass folder, one of its saved loops, or a loop exported
        from it (its faceloop.json)."""
        folder = Path(body["folder"]).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError("not a folder")
        for f, kind in ((folder / "recipe.json", "pass"), (folder.parent / "recipe.json", "saved loop"),
                        (folder / "faceloop.json", "export")):
            if f.is_file():
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    raise ValueError(f"couldn't read {f.name}: {e}") from None
                rec = d.get("recipe") if kind == "export" else d
                if not isinstance(rec, dict):
                    continue
                return {"recipe": _saved_recipe(rec), "kind": kind, "folder": str(f.parent)}
        raise ValueError("no recipe here: pick a pass folder (it holds recipe.json), one of its saved loops, "
                         "or a loop exported from faceloop")

    # ---- saved chains: the passes after a pass, kept by name (presets/chains/<name>.json)
    def _chains_dir(self) -> Path:
        return self.presets_dir / "chains"

    def api_chains(self, _q):
        out = {}
        d = self._chains_dir()
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                out[p.stem] = json.loads(p.read_text(encoding="utf-8")).get("links", [])
            except (OSError, ValueError, AttributeError):
                continue
        return {"chains": out}

    def api_chain_save(self, body):
        name = _safe_name(body.get("name") or "")
        if not name:
            raise ValueError("give the chain a name")
        links = body.get("links")
        if not isinstance(links, list) or not links:
            raise ValueError("there's no chain to save")
        clean = []
        for k, c in enumerate(links, 2):
            if not isinstance(c, dict):
                raise ValueError(f"pass {k} of the chain isn't one")
            c = {x: c[x] for x in ("preset", "recipe", "at", "stop", "off") if x in c}
            if c.get("recipe") is not None:
                try:
                    Recipe.from_dict(c["recipe"])
                except Exception as e:  # noqa: BLE001
                    raise ValueError(f"pass {k} of the chain: {e}") from None
            clean.append(c)
        p = self._chains_dir() / f"{name}.json"
        if p.exists() and not body.get("replace"):
            raise ValueError(f"there's already a chain called \"{name}\"")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"name": name, "links": clean}, indent=1), encoding="utf-8")
        return {"name": name}

    def api_chain_delete(self, body):
        self.discard([self._chains_dir() / (_safe_name(body.get("name") or "") + ".json")])
        return {"ok": True}

    def api_recent(self, _q):
        """Finished passes from catalog.csv in every output folder used, newest first."""
        rows = []
        for root in self.allowed_roots():
            cat = root / "catalog.csv"
            if not cat.exists():
                continue
            try:
                with open(cat, newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        folder = root / r.get("folder", "")
                        if not (folder / "recipe.json").exists():
                            continue
                        rows.append({"folder": str(folder), "date": r.get("date", ""), "name": r.get("name", ""),
                                     "ident": _ident_of(folder),
                                     "slug": r.get("slug", ""), "code": r.get("code", ""),
                                     "source": r.get("source", ""), "iterations": r.get("iterations", ""),
                                     "gan": r.get("gan", ""), "out": str(root)})
            except (OSError, csv.Error):
                continue
        rows.sort(key=lambda r: r["date"], reverse=True)
        return {"recent": rows[:40]}

    def api_recent_load(self, body):
        folder = Path(body["folder"]).expanduser().resolve()
        if not any(folder.is_relative_to(r) for r in self.allowed_roots()):
            raise ValueError("not a pass in a known output folder")
        return _saved_recipe(json.loads((folder / "recipe.json").read_text(encoding="utf-8")))

    def api_results(self, q):
        out = q.get("out", [""])[0] or self.settings.read().get("out", "")
        if not out:
            return {"out": "", "passes": []}
        root = Path(out).expanduser()
        self.remember_out(str(root))
        rows = []
        cat = root / "catalog.csv"
        done = {}
        if cat.exists():
            with open(cat, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    done[r["folder"]] = r
        # also show passes still running or stopped (no catalog row yet)
        for rec in sorted(root.glob("*/*/recipe.json")):
            folder = rec.parent
            rel = str(folder.relative_to(root))
            try:
                info = json.loads(rec.read_text())
            except json.JSONDecodeError:
                continue
            row = done.get(rel) or _catalog_row(folder)
            trimmed = trimmed_info(folder)
            sdirs = save_dirs(folder)
            saves = list(sdirs)
            sample = None
            if saves:   # the first frame of the last save, without sorting the whole folder
                with os.scandir(sdirs[saves[-1]]) as it:
                    names = [e.name for e in it if e.is_file() and not e.name.startswith(".")]
                sample = str(sdirs[saves[-1]] / min(names)) if names else None
            if sample is None and trimmed and trimmed["examples"]:
                sample = trimmed["examples"][0]
            rows.append({
                "folder": str(folder), "rel": rel, "source": folder.parent.name,
                "name": info.get("name", ""), "slug": info.get("slug", ""), "code": info.get("code", ""),
                "complete": bool(row), "date": (row or {}).get("date", ""),
                "gan": (row or {}).get("gan", ""), "description": (row or {}).get("cycles") or _describe(info),
                "trimmed": trimmed,
                "iterations": info.get("iterations"), "saves": saves,
                "save_dirs": [str(d) for d in sdirs.values()],
                "chained_from": info.get("source", {}).get("chained_from"),
                "chain": lineage(info.get("source") or {}),   # [root, {name, code, cycle, folder}, ...]
                "source_folder": info.get("source", {}).get("folder"),   # the frames the pass was made from
                "contact": [str(p) for p in sorted(folder.glob("contact_*.png"))],   # passes before sheets per save
                "sheets": _sheets_by_save(folder), "can_redo_sheets": (folder / ".contact").is_dir(),
                "progress_sheet": _progress_sheet(folder),
                "drift": drift_read(folder),
                "sample": sample, "recipe": _saved_recipe(info), "ident": _ident_of(folder),
                "mtime": rec.stat().st_mtime,
                **_read_notes(folder),
            })
        rows.sort(key=lambda r: r["mtime"], reverse=True)
        return {"out": str(root), "passes": rows}

    def thumbnail(self, path: Path, width: int) -> bytes:
        """A small WebP of an image, made once and kept in state/thumbs/."""
        import hashlib
        from PIL import Image
        st = path.stat()
        key = hashlib.sha1(f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{width}".encode()).hexdigest()
        cached = self.state_dir / "thumbs" / f"{key}.webp"
        if cached.exists():
            return cached.read_bytes()
        with Image.open(path) as im:
            im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else "RGB")
            if im.width > width:
                im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            im.save(tmp, "WEBP", quality=82, method=2)
        os.replace(tmp, cached)
        self._prune_thumbs(cached.parent)
        return cached.read_bytes()

    THUMBS_KEEP = 3000

    def _prune_thumbs(self, folder: Path) -> None:
        """Keep the thumbnail cache from growing for ever: past THUMBS_KEEP
        files, the least recently made go."""
        n = getattr(self, "_thumbs_made", 0) + 1
        self._thumbs_made = n
        if n % 100:
            return
        try:
            files = sorted(folder.glob("*.webp"), key=lambda p: p.stat().st_mtime)
            for p in files[:-self.THUMBS_KEEP]:
                p.unlink(missing_ok=True)
        except OSError:
            pass

    def file_allowed(self, path: Path) -> bool:
        try:
            p = path.expanduser().resolve()
        except OSError:
            return False
        if p.suffix.lower() not in (".png", ".webp", ".jpg", ".jpeg"):
            return False
        # a quick try's frames before: links (made here) to the source's own frames
        linked = Path(os.path.abspath(path.expanduser()))
        if linked.parent.name == "src" and linked.parent.parent.parent in (
                Path(os.path.abspath(self.state_dir / "try")), (self.state_dir / "try").resolve()):
            return True
        return any(p.is_relative_to(r) for r in self.allowed_roots())


def _ident_of(folder: Path) -> str | None:
    """What a saved pass makes (Recipe.ident), from its recipe.json."""
    try:
        # as the pass ran it: one made with a step since taken out isn't the same as its replacement
        return Recipe.from_dict(_saved_recipe(json.loads((folder / "recipe.json").read_text(encoding="utf-8"))), migrate=False).ident()
    except Exception:
        return None


def _describe(info: dict) -> str:
    """The catalog's one-line summary, for a pass with no catalog row yet (running or stopped)."""
    try:
        return describe_recipe(Recipe.from_dict(_saved_recipe(info), migrate=False))   # as it ran
    except Exception:
        return ""


def _saved_recipe(info: dict) -> dict:
    """A pass's recipe.json as a recipe to load: everything the pass ran on
    (colour hold, an old pass-wide turn ...), the bookkeeping left out."""
    return {k: v for k, v in info.items() if k not in ("code", "slug", "engine", "source", "version")}


CATALOG_ROW = "catalog_row.json"   # a deleted pass's catalog.csv row, in its folder (in the Trash)


def _catalog_row(folder: Path) -> dict | None:
    """A pass put back from the Trash: its catalog row, kept in the folder."""
    try:
        r = json.loads((folder / CATALOG_ROW).read_text(encoding="utf-8"))
        return r if isinstance(r, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _sheets_by_save(folder: Path) -> dict:
    """{"25": [sheet paths], ...}: each saved loop's step sheets (WebP, or
    PNG from older versions)."""
    out: dict = {}
    d = folder / "contact"
    if d.is_dir():
        for p in sorted(p for p in d.iterdir() if re.match(r"c\d{4}_.+\.(webp|png)$", p.name)):
            out.setdefault(str(int(p.name[1:5])), []).append(str(p))
    return out


def _progress_sheet(folder: Path) -> str | None:
    p = folder / "contact" / "progress.webp"
    return str(p) if p.exists() else None


def _read_notes(folder: Path) -> dict:
    try:
        d = json.loads((folder / "notes.json").read_text(encoding="utf-8"))
        return {"star": bool(d.get("star")), "note": str(d.get("note", ""))}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {"star": False, "note": ""}


def drive_space(path) -> dict | None:
    """Free space on the drive a folder is (or will be) on: {free, dev, drive},
    drive being its volume's name (the Mac's own disk is "this Mac's disk")."""
    p = Path(path).expanduser()
    while not p.exists():
        if p.parent == p:
            return None
        p = p.parent
    try:
        import shutil
        st = p.stat()
        free = shutil.disk_usage(p).free
    except OSError:
        return None
    top = p.resolve()
    while top.parent != top:
        try:
            if top.parent.stat().st_dev != st.st_dev:
                break
        except OSError:
            break
        top = top.parent
    name = top.name if str(top).startswith("/Volumes/") else ("this Mac's disk" if top == Path("/") else str(top))
    return {"free": free, "dev": st.st_dev, "drive": name}


def saved_loops(folder: Path) -> list[dict]:
    """The saved loops of a pass folder so far: [{cycle, dir, first}], in
    cycle order; first is the first frame written there (or None)."""
    out = []
    for cycle, d in save_dirs(folder).items():
        try:
            with os.scandir(d) as it:
                names = [e.name for e in it if e.is_file() and not e.name.startswith(".")]
        except OSError:
            names = []
        out.append({"cycle": cycle, "dir": str(d), "first": str(d / min(names)) if names else None,
                    "count": len(names)})
    return out


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9 ._-]", "", s or "").strip()[:60]


# ----------------------------------------------------------------- http
GET_ROUTES = {"/api/models": "api_models", "/api/settings": "api_settings", "/api/queue": "api_queue",
              "/api/presets": "api_presets", "/api/results": "api_results", "/api/chains": "api_chains",
              "/api/estimate/status": "api_estimate_status", "/api/recent": "api_recent",
              "/api/log": "api_log", "/api/frames": "api_frames", "/api/try/status": "api_try_status",
              "/api/models/engines": "api_model_engines", "/api/results/size": "api_results_size",
              "/api/results/export_status": "api_results_export_status",
              "/api/results/keep_plan": "api_results_keep_plan",
              "/api/update/status": "api_update_status", "/api/matte/status": "api_matte_status",
              "/api/convert/status": "api_convert_status",
              "/api/dirs": "api_dirs", "/api/check/status": "api_check_status",
              "/api/speedtest/status": "api_speedtest_status"}
POST_ROUTES = {"/api/pick_folder": "api_pick_folder", "/api/source": "api_source", "/api/session": "api_session",
               "/api/preview": "api_preview", "/api/estimate/start": "api_estimate_start",
               "/api/estimate/cancel": "api_estimate_cancel", "/api/recent/load": "api_recent_load",
               "/api/throttle": "api_throttle", "/api/settings/delete": "api_delete_setting",
               "/api/settings/notify": "api_notify_setting", "/api/settings/sheets": "api_sheets_setting",
               "/api/queue/add": "api_queue_add", "/api/queue/action": "api_queue_action",
               "/api/presets/load": "api_preset_load", "/api/presets/save": "api_preset_save",
               "/api/presets/delete": "api_preset_delete", "/api/presets/rename": "api_preset_rename",
               "/api/chains/save": "api_chain_save", "/api/chains/delete": "api_chain_delete",
               "/api/recipe/from_folder": "api_recipe_from_folder",
               "/api/presets/compare": "api_preset_compare", "/api/log/clear": "api_log_clear",
               "/api/try/start": "api_try_start", "/api/try/cancel": "api_try_cancel",
               "/api/models/download": "api_model_download", "/api/models/delete": "api_model_delete",
               "/api/models/engines/reset": "api_model_engines_reset",
               "/api/models/engines/clear_unused": "api_model_engines_clear_unused",
               "/api/models/engines/try_again": "api_model_engines_try_again",
               "/api/models/download_many": "api_model_download_many", "/api/check/start": "api_check_start",
               "/api/speedtest/start": "api_speedtest_start", "/api/speedtest/cancel": "api_speedtest_cancel",
               "/api/results/note": "api_results_note", "/api/results/export": "api_results_export", "/api/results/sheets": "api_results_sheets", "/api/results/delete": "api_results_delete",
               "/api/reveal": "api_reveal", "/api/update": "api_update", "/api/patch": "api_patch",
               "/api/quit": "api_quit",
               "/api/convert/check": "api_convert_check", "/api/convert/preview": "api_convert_preview",
               "/api/convert/start": "api_convert_start", "/api/convert/cancel": "api_convert_cancel",
               "/api/matte/check": "api_matte_check", "/api/matte/recheck": "api_matte_recheck", "/api/matte/start": "api_matte_start",
               "/api/matte/cancel": "api_matte_cancel"}


LOCAL_ONLY = {"/api/pick_folder", "/api/reveal"}   # they open windows on this Mac
MAC_ONLY = {"/api/patch", "/api/quit"}   # change or end what runs: only from the Mac itself, not over the network


def lan_key(state_dir: Path, new: bool = False) -> str:
    """The access key other devices need, kept in state/lan_key.txt so
    bookmarks keep working (new=True makes a fresh one)."""
    import secrets
    f = Path(state_dir) / "lan_key.txt"
    if not new:
        try:
            k = f.read_text().strip()
            if len(k) >= 16:
                return k
        except OSError:
            pass
    k = secrets.token_urlsafe(18)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(k + "\n")
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass
    return k


def lan_addresses() -> list[str]:
    """Names and addresses other devices can reach this machine by."""
    import socket
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))          # no packet is sent; picks the LAN interface
        out.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    host = socket.gethostname()
    if host:
        out.append(host if host.endswith(".local") else host + ".local")
    return [a for a in dict.fromkeys(out) if a and not a.startswith("127.")]


def make_handler(app: App, port: int, lan: bool = False, key: str | None = None):
    """lan: other devices may connect, with the access key (once per browser,
    as ?key=...; it's then kept in a cookie). This Mac never needs the key."""
    import hmac
    import ipaddress
    import socket
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    me = {socket.gethostname().lower()}
    me |= {h + ".local" for h in me if not h.endswith(".local")}

    def lan_host_ok(host: str) -> bool:
        # Names that can't be an attacker's domain (DNS rebinding): IP
        # addresses, this machine's name, and .local names.
        if host in allowed_hosts:
            return True
        name, _, prt = host.rpartition(":")
        if prt != str(port) or not name:
            return False
        name = name.strip("[]").lower()
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            return name in me or name.endswith(".local")

    class Handler(BaseHTTPRequestHandler):
        server_version = "faceloop"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _local(self) -> bool:
            try:
                return ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                return False

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            return lan_host_ok(host) if lan else host in allowed_hosts

        def _cookie_key(self) -> str:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "faceloop_key":
                    return v
            return ""

        def _gate(self) -> bool:
            """True if the request may go on; otherwise it has been answered."""
            if not self._host_ok():
                self._send(403, b"forbidden", "text/plain")
                return False
            if self._local() or not lan:
                return True
            u = urlparse(self.path)
            given = parse_qs(u.query).get("key", [""])[0]
            if given and hmac.compare_digest(given, key or ""):
                # remember it in this browser, and drop it from the address bar
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"faceloop_key={key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict")
                self.end_headers()
                return False
            if hmac.compare_digest(self._cookie_key(), key or ""):
                if u.path in LOCAL_ONLY:
                    self._json(400, {"error": "that opens a window on the Mac running faceloop; "
                                              "type the path instead"})
                    return False
                if u.path in MAC_ONLY:
                    self._json(400, {"error": "that only works on the Mac running faceloop"})
                    return False
                return True
            self._send(403, b"faceloop: open the link with ?key=... printed in the terminal on the Mac "
                            b"(or in state/lan_key.txt there)", "text/plain; charset=utf-8")
            return False

        def _send(self, code, body: bytes, ctype: str, cache: bool = False, etag: str | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if etag:   # the browser keeps it and asks again with If-None-Match (304 if unchanged)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
            else:
                self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _call(self, name, arg):
            try:
                self._json(200, getattr(app, name)(arg))
            except (RecipeError, ValueError, KeyError, FileNotFoundError) as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                app.logbook.add(f"FAILED in {name}: " + traceback.format_exc(), "gui")
                if not app.tee:
                    traceback.print_exc()
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):
            if not self._gate():
                return
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if u.path in GET_ROUTES:
                return self._call(GET_ROUTES[u.path], parse_qs(u.query))
            if u.path in ("/api/file", "/api/thumb"):
                qs = parse_qs(u.query)
                p = Path(qs.get("path", [""])[0])
                if not app.file_allowed(p) or not p.is_file():
                    return self._send(404, b"not found", "text/plain")
                st = p.stat()
                tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}-{u.path[-4:]}{qs.get("w", [""])[0]}"'
                if self.headers.get("If-None-Match") == tag:
                    self.send_response(304)
                    self.send_header("ETag", tag)
                    self.end_headers()
                    return
                if u.path == "/api/thumb":
                    w = max(64, min(2048, int(qs.get("w", ["480"])[0] or 480)))
                    try:
                        body, ctype = app.thumbnail(p, w), "image/webp"
                    except Exception:  # noqa: BLE001  (not an image PIL reads: send it as it is)
                        body, ctype = p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                else:
                    body, ctype = p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                return self._send(200, body, ctype, etag=tag)
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self._gate():
                return
            u = urlparse(self.path)
            if u.path not in POST_ROUTES:
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "bad JSON"})
            self._call(POST_ROUTES[u.path], body)

    return Handler


def serve(port: int = 8765, open_browser: bool = True, app: App | None = None, lan: bool = False,
          new_key: bool = False, tab: str = ""):
    """lan: listen on every network interface; other devices need the
    access key (printed here, kept in state/lan_key.txt). tab: the tab the
    browser opens on (e.g. "mattes")."""
    app = app or App()
    import sys
    try:   # a crash inside native code (ffmpeg, torch) still leaves every thread's Python stack in the log
        import faulthandler
        faulthandler.enable(file=sys.__stderr__, all_threads=True)
    except (AttributeError, OSError, ValueError):   # no real stderr (io.UnsupportedOperation is both)
        pass
    if not app.tee:  # terminal output (warnings, errors) also goes to the Log tab
        sys.stdout = _Tee(sys.stdout, app.logbook, "terminal")
        sys.stderr = _Tee(sys.stderr, app.logbook, "terminal")
        app.tee = True
    note = last_exit(app.state_dir, app.logbook, app.models.weights_dir)
    app.logbook.add("GUI started\n" + environment(), "gui")
    if note:
        app.logbook.add(note, "gui")
    mark_running(app.state_dir, app.started_head)
    trim_terminal_log(app.state_dir / "gui-terminal.txt")
    try:   # launchctl stop / kill: quit as Ctrl-C does, so it isn't taken for a crash next time
        import signal

        def _term(*_a):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _term)
    except (ValueError, OSError):   # not the main thread (tests)
        pass
    app.port = port
    key = lan_key(app.state_dir, new=new_key) if lan else None
    httpd = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port), make_handler(app, port, lan, key))
    url = f"http://127.0.0.1:{port}/"
    print(f"faceloop GUI on {url}  (device {app.device}; Ctrl-C to quit)")
    if lan:
        addrs = lan_addresses()
        print("On the local network, open one of these once on each device (the browser then remembers the key):")
        for a in addrs or ["<this Mac's address>"]:
            print(f"  http://{a}:{port}/?key={key}")
        print("Anyone with that link can run and delete passes here: share it only on a network you trust.\n"
              "(`--new-key` makes a new one, and old links stop working.)")
        app.logbook.add(f"GUI open on the local network at {', '.join(addrs) or '?'} port {port}", "gui")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url + (f"#{tab}" if tab else ""))).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye; queued and stopped jobs will be there next time")
    finally:
        httpd.server_close()
        app.clean_exit()
    return app
