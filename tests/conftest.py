import pytest


@pytest.fixture(autouse=True)
def _no_size_lookups(monkeypatch):
    """The GUI looks up download sizes on the model hosts; not in tests."""
    from faceloop.gui import App
    monkeypatch.setattr(App, "LOOK_UP_SIZES", False)
