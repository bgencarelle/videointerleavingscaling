#!/usr/bin/env bash
# One-time setup on an Apple Silicon Mac: Homebrew Python + venv + native libwebp.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "note: faceloop is made for Apple Silicon Macs; continuing anyway"
fi
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is needed: https://brew.sh" >&2
  exit 1
fi

PYFORMULA="python@3.13"
brew list "$PYFORMULA" >/dev/null 2>&1 || brew install "$PYFORMULA"
brew list webp >/dev/null 2>&1 || brew install webp

PY="$(brew --prefix "$PYFORMULA")/bin/python3.13"
"$PY" - <<'PYCHECK'
import platform, sys
if platform.system() == "Darwin" and platform.machine() != "arm64":
    sys.exit("this Python is not native arm64 (Rosetta). Check your Homebrew install.")
PYCHECK

[[ -d .venv ]] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if ! xcode-select -p >/dev/null 2>&1; then
  echo
  echo "note: Xcode's command line tools aren't installed. EEDI2, NNEDI3, MetalFX and Apple's"
  echo "upscalers need them; everything else works without. To add them: xcode-select --install"
fi

echo
echo "Setup done. Next: double-click faceloop.command (or run .venv/bin/python -m faceloop gui)."
echo "Download AI models when you want them: the Models tab, or the Download button on a step."
echo "The Models tab's Check setup tests this Mac; Run speed tests times the models you have."
