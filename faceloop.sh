#!/bin/bash
# faceloop as a background service, for use over ssh. From the faceloop folder:
#
#   ./faceloop.sh start      start it in the background (for other devices too); returns once it answers
#   ./faceloop.sh stop       quit cleanly: a running pass stops at a resume point and stays queued
#   ./faceloop.sh restart    restart in place (a running pass continues), or start if it isn't running
#   ./faceloop.sh update     get the latest code from GitHub, then restart in place
#   ./faceloop.sh status     running or not, and what it's doing
#   ./faceloop.sh log        follow the log (Ctrl-C stops following; faceloop keeps running)
#   ./faceloop.sh link       the links (with the access key) for other devices
#
# It keeps running after you log out. "start --local" starts it for this Mac
# only. FACELOOP_PORT=8766 for another port; FACELOOP_PYTHON=... for another
# Python than the folder's .venv.

set -u
cd "$(dirname "$0")" || exit 1
PORT="${FACELOOP_PORT:-8765}"
PY="${FACELOOP_PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
OUT="state/gui-terminal.txt"
mkdir -p state

answers() { curl -s -m 3 "http://127.0.0.1:$PORT/api/update/status" >/dev/null 2>&1; }

start() {
    if answers; then
        echo "faceloop is already running on port $PORT"
        return 0
    fi
    local lan="--lan"
    [ "${1:-}" = "--local" ] && lan=""
    echo "--- started $(date '+%Y-%m-%d %H:%M:%S') ---" >> "$OUT"
    # nohup, input from nowhere, output to a file: it keeps running after the ssh session ends
    nohup "$PY" -m faceloop gui $lan --no-browser --port "$PORT" < /dev/null >> "$OUT" 2>&1 &
    echo $! > state/gui.pid
    disown 2>/dev/null
    printf "starting"
    for _ in $(seq 1 120); do
        if answers; then
            echo " - running on port $PORT"
            [ -n "$lan" ] && link
            return 0
        fi
        if ! kill -0 "$(cat state/gui.pid)" 2>/dev/null; then
            echo " - it didn't start; the end of $OUT:"
            tail -n 20 "$OUT"
            return 1
        fi
        printf "."
        sleep 1
    done
    echo " - still not answering after 2 minutes; see $OUT"
    return 1
}

link() {
    local key
    key="$(cat state/lan_key.txt 2>/dev/null)"
    if [ -z "$key" ]; then
        echo "no access key yet (it's made when faceloop first starts for other devices)"
        return 1
    fi
    echo "Open once on each device (the browser then remembers the key):"
    echo "  http://$(scutil --get LocalHostName 2>/dev/null || hostname -s).local:$PORT/?key=$key"
    for ip in $(ipconfig getifaddr en0 2>/dev/null) $(ipconfig getifaddr en1 2>/dev/null); do
        echo "  http://$ip:$PORT/?key=$key"
    done
}

case "${1:-}" in
    start)   start "${2:-}" ;;
    stop)    "$PY" -m faceloop stop --port "$PORT" ;;
    restart) if answers; then "$PY" -m faceloop update --no-pull --port "$PORT"; else start "${2:-}"; fi ;;
    update)  if answers; then "$PY" -m faceloop update --port "$PORT"; else git pull --ff-only && start; fi ;;
    status)  "$PY" -m faceloop status --port "$PORT" ;;
    log)     tail -n 40 -f state/log.txt ;;
    link)    link ;;
    *)       sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
