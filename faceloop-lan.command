#!/bin/bash
# Double-click in Finder: the faceloop GUI, also for other devices on your network.
# The terminal prints the link (with its access key) to open on them.
cd "$(dirname "$0")" && exec .venv/bin/python -m faceloop gui --lan
