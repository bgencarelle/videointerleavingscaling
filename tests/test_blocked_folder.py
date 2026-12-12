"""A folder macOS keeps private (Desktop, Documents, ...): a message that says
what to do, not just "Operation not permitted"."""
import errno
from pathlib import Path

import pytest

from faceloop import imageio
from faceloop.imageio import FolderBlocked, blocked_text, list_frames, protected_place


def test_which_places_are_protected():
    home = Path.home()
    assert protected_place(home / "Documents" / "faces") == "Documents"
    assert protected_place(home / "Desktop") == "Desktop"
    assert protected_place(home / "Library" / "Mobile Documents" / "x") == "iCloud Drive"
    assert protected_place(home / "frames") is None and protected_place(Path("/Volumes/x")) is None
    assert protected_place(home / "Documentsfoo") is None


def test_the_message_says_what_to_do(tmp_path, monkeypatch):
    d = Path.home() / "Documents" / "newFaceRaws"
    e = PermissionError(errno.EPERM, "Operation not permitted")
    t = blocked_text(d, e)
    assert "Documents" in t and "outside Desktop, Documents" in t and "Full Disk" not in t
    assert blocked_text(tmp_path, e) == f"can't read {tmp_path}: Operation not permitted"

    def refuse(self):
        raise e
    monkeypatch.setattr(Path, "iterdir", refuse)
    with pytest.raises(FolderBlocked, match="can't read"):
        list_frames(tmp_path)
    assert issubclass(FolderBlocked, ValueError) and imageio.FolderBlocked is FolderBlocked
