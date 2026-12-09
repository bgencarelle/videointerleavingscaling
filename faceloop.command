#!/bin/bash
# Double-click in Finder to open the faceloop GUI.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "faceloop isn't set up on this Mac yet: running ./setup.sh first (a few minutes, once)."
  echo
  if ! ./setup.sh; then
    echo
    echo "Setup didn't finish (see above). Fix that, then double-click this file again."
    read -r -p "Press Enter to close. "
    exit 1
  fi
fi
exec .venv/bin/python -m faceloop gui
