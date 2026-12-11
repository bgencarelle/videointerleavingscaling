import pytest


@pytest.fixture(autouse=True)
def _no_size_lookups(monkeypatch):
    """The GUI looks up download sizes on the model hosts; not in tests."""
    from faceloop.gui import App
    monkeypatch.setattr(App, "LOOK_UP_SIZES", False)


@pytest.fixture(autouse=True)
def _choose_in_the_foreground(monkeypatch):
    """Tests check what a pass chooses on its first run at a size: no
    preparing in the background (coreml.in_background) unless a test asks."""
    from faceloop import nesteps
    from faceloop.models import engines
    monkeypatch.setattr(engines, "BACKGROUND", False)
    monkeypatch.setattr(nesteps, "BACKGROUND", False)


@pytest.fixture(autouse=True)
def _own_trash(monkeypatch, tmp_path_factory):
    """Deleting moves to the Trash: in tests, a Trash of their own."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("xdg")))


@pytest.fixture(autouse=True)
def _no_notifications(monkeypatch):
    """A finished pass posts a macOS notification: not from tests."""
    from faceloop.gui import App
    monkeypatch.setattr(App, "NOTIFY_HERE", False)
