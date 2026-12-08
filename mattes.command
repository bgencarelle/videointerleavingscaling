#!/bin/bash
# Double-click in Finder: the faceloop GUI, opened on its Mattes tab
# (if faceloop is running already, only the tab opens in the browser).
cd "$(dirname "$0")" && exec .venv/bin/python -m faceloop mattes
