#!/bin/bash
# faceloop as a background service, for use over ssh. From the faceloop folder:
#
#   ./faceloop.sh install    make it a service: starts when you log in on the Mac, comes back
#                            after a crash, and installs a `faceloop` command (then: faceloop status)
#   ./faceloop.sh uninstall  undo install (stops it cleanly first)
#   ./faceloop.sh start      start it in the background (for other devices too); returns once it answers
#   ./faceloop.sh stop       quit cleanly: a running pass stops at a resume point and stays queued
#   ./faceloop.sh restart    restart in place (a running pass continues), or start if it isn't running
#   ./faceloop.sh update     get the latest code from GitHub, then restart in place
#   ./faceloop.sh status     running or not, what it's doing, and whether it's a service
#   ./faceloop.sh log        follow the log (Ctrl-C stops following; faceloop keeps running)
#   ./faceloop.sh link       the links (with the access key) for other devices
#
# It keeps running after you log out. "start --local" / "install --local"
# serve this Mac only. FACELOOP_PORT=8766 for another port; FACELOOP_PYTHON=...
# for another Python than the folder's .venv.

set -u
# the folder this script is really in, also when it's run through the `faceloop` link
SELF="$0"
while [ -L "$SELF" ]; do
    link="$(readlink "$SELF")"
    case "$link" in /*) SELF="$link" ;; *) SELF="$(dirname "$SELF")/$link" ;; esac
done
cd "$(dirname "$SELF")" || exit 1
HERE="$(pwd)"
SELF="$HERE/$(basename "$SELF")"
PORT="${FACELOOP_PORT:-8765}"
PY="${FACELOOP_PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
OUT="state/gui-terminal.txt"
mkdir -p state

LABEL="com.faceloop.gui"
[ "$PORT" = 8765 ] || LABEL="com.faceloop.gui.$PORT"
AGENTS="${FACELOOP_AGENTS_DIR:-$HOME/Library/LaunchAgents}"
PLIST="$AGENTS/$LABEL.plist"

answers() { curl -s -m 3 "http://127.0.0.1:$PORT/api/update/status" >/dev/null 2>&1; }
installed() { [ -f "$PLIST" ]; }

# launchd's domain for this user: the login session's when someone is logged in
# on the Mac's screen, otherwise the user's own (e.g. only over ssh)
domain() {
    local uid; uid="$(id -u)"
    if launchctl print "gui/$uid" >/dev/null 2>&1; then echo "gui/$uid"; else echo "user/$uid"; fi
}
loaded() { launchctl print "$(domain)/$LABEL" >/dev/null 2>&1; }

# take the service out of launchd, in either domain (one installed over ssh with nobody
# logged in is in the user's own), and wait until launchd has really let go: bootout
# returns before that, and loading it again too soon fails with "5: Input/output error"
unload() {
    local uid d; uid="$(id -u)"
    for d in "gui/$uid" "user/$uid"; do
        launchctl print "$d/$LABEL" >/dev/null 2>&1 && launchctl bootout "$d/$LABEL" 2>/dev/null
    done
    for _ in $(seq 1 30); do
        launchctl print "gui/$uid/$LABEL" >/dev/null 2>&1 || launchctl print "user/$uid/$LABEL" >/dev/null 2>&1 || return 0
        sleep 0.5
    done
    echo "launchd is still holding the old $LABEL after 15 seconds"
    return 1
}

# load the service: enabled first (launchd refuses a disabled one with the same error 5),
# and a few tries, for launchd still letting go of an old one
load() {
    local err=""
    launchctl enable "$(domain)/$LABEL" 2>/dev/null
    for _ in 1 2 3 4 5; do
        err="$(launchctl bootstrap "$(domain)" "$PLIST" 2>&1)" && return 0
        loaded && return 0   # it got there anyway
        sleep 1
    done
    echo "$err"
    echo "launchd refused $PLIST"
    plutil -lint "$PLIST" 2>&1 | grep -v ': OK$'
    echo "what launchd has for it:"
    launchctl print "$(domain)/$LABEL" 2>&1 | head -n 15
    echo "if it keeps refusing: ./faceloop.sh uninstall, log out of the Mac and back in, then ./faceloop.sh install"
    return 1
}

wait_until_up() {   # pid-or-empty: prints dots until it answers (2 minutes)
    printf "starting"
    for _ in $(seq 1 120); do
        if answers; then
            echo " - running on port $PORT"
            return 0
        fi
        if [ -n "${1:-}" ] && ! kill -0 "$1" 2>/dev/null; then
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

start() {
    if answers; then
        echo "faceloop is already running on port $PORT"
        return 0
    fi
    echo "--- started $(date '+%Y-%m-%d %H:%M:%S') ---" >> "$OUT"
    if installed; then   # the service: launchd starts it, and keeps it going
        loaded || load || return 1
        launchctl kickstart "$(domain)/$LABEL" || { echo "launchd didn't start it; try ./faceloop.sh install again"; return 1; }
        wait_until_up "" && link_if_lan
        return
    fi
    local lan="--lan"
    [ "${1:-}" = "--local" ] && lan=""
    # nohup, input from nowhere, output to a file: it keeps running after the ssh session ends
    nohup "$PY" -m faceloop gui $lan --no-browser --port "$PORT" < /dev/null >> "$OUT" 2>&1 &
    echo $! > state/gui.pid
    disown 2>/dev/null
    wait_until_up "$(cat state/gui.pid)" && [ -n "$lan" ] && link
}

link_if_lan() { grep -q -- "--lan" "$PLIST" 2>/dev/null && link; return 0; }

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

xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }

install() {
    command -v launchctl >/dev/null 2>&1 || { echo "install needs macOS (launchd)"; return 1; }
    local lan="--lan" py
    [ "${1:-}" = "--local" ] && lan=""
    py="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"   # launchd needs whole paths
    [ -x "$py" ] || { echo "no Python at $PY: run ./setup.sh first"; return 1; }
    if answers; then   # one started by hand (or an older service): quit it cleanly, the service takes over
        echo "stopping the faceloop running now (a running pass stops at a resume point and continues)..."
        "$PY" -m faceloop stop --port "$PORT" || return 1
    fi
    unload || return 1
    mkdir -p "$AGENTS"
    {
        echo '<?xml version="1.0" encoding="UTF-8"?>'
        echo '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'
        echo '<plist version="1.0"><dict>'
        echo "  <key>Label</key><string>$LABEL</string>"
        echo '  <key>ProgramArguments</key><array>'
        for a in "$py" -m faceloop gui $lan --no-browser --port "$PORT"; do echo "    <string>$(xml "$a")</string>"; done
        echo '  </array>'
        echo "  <key>WorkingDirectory</key><string>$(xml "$HERE")</string>"
        echo '  <key>RunAtLoad</key><true/>'
        echo '  <!-- back after a crash; a clean quit (faceloop stop, Quit) stays quit -->'
        echo '  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>'
        echo '  <key>ThrottleInterval</key><integer>10</integer>'
        echo '  <!-- full speed, as an app would get: not throttled like a background job -->'
        echo '  <key>ProcessType</key><string>Interactive</string>'
        echo "  <key>StandardOutPath</key><string>$(xml "$HERE/$OUT")</string>"
        echo "  <key>StandardErrorPath</key><string>$(xml "$HERE/$OUT")</string>"
        echo '  <key>EnvironmentVariables</key><dict>'
        echo '    <key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>'
        echo '    <key>LANG</key><string>en_US.UTF-8</string>'
        echo '    <key>PYTHONUNBUFFERED</key><string>1</string>'
        echo '  </dict>'
        echo '</dict></plist>'
    } > "$PLIST.tmp" && mv "$PLIST.tmp" "$PLIST"
    echo "--- service installed $(date '+%Y-%m-%d %H:%M:%S') ---" >> "$OUT"
    load || return 1
    echo "installed: $PLIST"
    echo "  it starts when you log in on this Mac and comes back if it crashes"
    install_command
    wait_until_up "" && link_if_lan
}

install_command() {   # a `faceloop` command on the PATH, pointing at this script
    local d
    for d in /opt/homebrew/bin /usr/local/bin "$HOME/bin" "$HOME/.local/bin"; do
        if [ -d "$d" ] && [ -w "$d" ]; then
            if [ -e "$d/faceloop" ] && [ ! -L "$d/faceloop" ]; then continue; fi   # not ours: leave it
            ln -sf "$HERE/faceloop.sh" "$d/faceloop"
            echo "  command: faceloop (in $d) — e.g. faceloop status, faceloop update"
            case ":$PATH:" in *":$d:"*) ;; *) echo "  ($d isn't on your PATH in this shell; or use $HERE/faceloop.sh)";; esac
            return 0
        fi
    done
    echo "  (no folder on the PATH to put a faceloop command in; use $HERE/faceloop.sh)"
}

uninstall() {
    command -v launchctl >/dev/null 2>&1 || { echo "uninstall needs macOS (launchd)"; return 1; }
    if ! installed; then echo "not installed as a service"; return 0; fi
    if answers; then "$PY" -m faceloop stop --port "$PORT" || return 1; fi
    unload
    rm -f "$PLIST"
    local d
    for d in /opt/homebrew/bin /usr/local/bin "$HOME/bin" "$HOME/.local/bin"; do
        [ -L "$d/faceloop" ] && [ "$(readlink "$d/faceloop")" = "$HERE/faceloop.sh" ] && rm -f "$d/faceloop"
    done
    echo "uninstalled: it won't start at login any more (./faceloop.sh start still works)"
}

status() {
    "$PY" -m faceloop status --port "$PORT"
    local rc=$?
    if installed; then
        echo "  service: installed (starts at login, comes back after a crash; ./faceloop.sh uninstall to undo)"
    else
        echo "  service: not installed (./faceloop.sh install makes it start at login)"
    fi
    return $rc
}

case "${1:-}" in
    install)   install "${2:-}" ;;
    uninstall) uninstall ;;
    start)     start "${2:-}" ;;
    stop)      "$PY" -m faceloop stop --port "$PORT" ;;
    restart)   if answers; then "$PY" -m faceloop update --no-pull --port "$PORT"; else start "${2:-}"; fi ;;
    update)    if answers; then "$PY" -m faceloop update --port "$PORT"; else git pull --ff-only && start; fi ;;
    status)    status ;;
    log)       tail -n 40 -f state/log.txt ;;
    link)      link ;;
    *)         sed -n '2,17p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
