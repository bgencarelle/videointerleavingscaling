#!/bin/bash
# Number already-cut folders the way faceloop's Mattes tab now does, step by step.
#
#   double-click number-folders.command in Finder, or run ./number-folders.command
#
# It asks for the source folder (the original targets, e.g. a/ holding b ... z),
# your float and face folders, and the first number (24). The source's
# subfolders are numbered by creation date, oldest first (ties: by name); only
# subfolders holding images count, hidden ones never, as in faceloop. Then, in
# the float folder, NAME becomes 255_<n>_NAME and in the face folder <n>_NAME.
# You see every rename first and nothing changes until you say y. An undo
# script (number-folders-undo-<time>.sh) is written next to this one.
#
# Folders: drag one from Finder into this window, type or paste its path
# (Tab completes), or press Enter for a Finder picker.

set -u
TAB="$(printf '\t')"
HERE="$(cd "$(dirname "$0")" && pwd)"

say() { printf '%s\n' "$*"; }
pad() {   # text padded to a width in characters (printf counts bytes, and → is three)
    local s="$1"
    while [ "${#s}" -lt "$2" ]; do s="$s "; done
    printf '%s' "$s"
}
bold() { printf '\033[1m%s\033[0m\n' "$*"; }
warn() { printf '\033[33m%s\033[0m\n' "$*"; }
finish() {   # keep a double-clicked window open long enough to read it
    echo
    [ -t 0 ] && read -r -p "Press Enter to close. " _
    exit "${1:-0}"
}

# ---------------------------------------------------------------- folders
clean_path() {   # what Terminal gives for a dragged or pasted folder → a plain path
    local p="$1"
    p="${p#"${p%%[![:space:]]*}"}"; p="${p%"${p##*[![:space:]]}"}"           # trim spaces
    case "$p" in \'*\') p="${p:1:${#p}-2}" ;; \"*\") p="${p:1:${#p}-2}" ;; esac   # quotes
    p="$(printf '%s' "$p" | sed 's/\\\(.\)/\1/g')"                            # "my\ folder"
    case "$p" in "~"|"~/"*) p="$HOME${p:1}" ;; esac
    [ "$p" != "/" ] && p="${p%/}"
    printf '%s' "$p"
}

pick_folder() {   # Finder's chooser (macOS); prints the path, nothing if cancelled
    command -v osascript >/dev/null 2>&1 || return 1
    osascript -e "POSIX path of (choose folder with prompt \"$1\")" 2>/dev/null | sed 's:/$::'
}

ask_folder() {   # prompt default → sets REPLY_DIR
    local prompt="$1" def="${2:-}" ans
    while :; do
        if [ -n "$def" ]; then
            read -r -e -p "$prompt [Enter: $def] " ans || finish 1
        else
            read -r -e -p "$prompt (drag it here, or Enter for a picker): " ans || finish 1
        fi
        if [ -z "$ans" ]; then
            if [ -n "$def" ]; then REPLY_DIR="$def"; return; fi
            ans="$(pick_folder "$prompt")" || { warn "  no picker here: drag the folder in or type its path"; continue; }
            [ -n "$ans" ] || { warn "  cancelled"; continue; }
        fi
        ans="$(clean_path "$ans")"
        if [ -d "$ans" ]; then REPLY_DIR="$(cd "$ans" && pwd)"; return; fi
        warn "  not a folder: $ans"
    done
}

# ---------------------------------------------------------------- numbering
PY=""
for c in "$HERE/.venv/bin/python" python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import os' >/dev/null 2>&1; then PY="$c"; break; fi
done
created() {   # as faceloop reads it: birth time to the fraction of a second, else modification time
    if [ -n "$PY" ]; then
        "$PY" -c 'import os, sys; s = os.stat(sys.argv[1]); print(repr(getattr(s, "st_birthtime", None) or s.st_mtime))' "$1"
    elif stat -f %B "$1" >/dev/null 2>&1; then
        stat -f %B "$1"
    else
        local b; b=$(stat -c %W "$1"); [ "$b" -gt 0 ] 2>/dev/null && echo "$b" || stat -c %Y "$1"
    fi
}
when() {   # readable date for a creation time
    local t="${1%%.*}"
    date -r "$t" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d "@$t" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "$1"
}
has_images() {
    find "$1" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \) \
        ! -name '.*' -print -quit | grep -q .
}
skipped() {
    local s
    for s in ${SKIPS[@]+"${SKIPS[@]}"}; do [ "$s" = "$1" ] && return 0; done
    return 1
}

ALL=""   # "time<TAB>name", every subfolder with images, oldest first
collect() {
    local d name list
    list=$(mktemp)
    for d in "$SRC"/*/; do
        [ -d "$d" ] || continue
        name=$(basename "$d")
        case "$name" in .*) continue ;; esac
        has_images "$d" && printf '%s\t%s\n' "$(created "$d")" "$name" >> "$list"
    done
    if sort -V </dev/null >/dev/null 2>&1; then
        ALL=$(sort -t "$TAB" -k1,1g -k2,2V "$list")
    else
        ALL=$(sort -t "$TAB" -k1,1g -k2,2 "$list")
    fi
    rm -f "$list"
}

# what happens to one folder: sets ACTION (rename|done|leftover|missing|clash)
check_one() {   # dir prefix name
    local from="$1/$3" to="$1/$2$3"
    if [ -d "$to" ]; then
        if [ -d "$from" ]; then ACTION=leftover; else ACTION=done; fi
    elif [ ! -d "$from" ]; then ACTION=missing
    elif [ -e "$to" ]; then ACTION=clash
    else ACTION=rename
    fi
}

TODO=0; DONE=0; MISSING=0; PROBLEMS=0
show_plan() {   # prints the table, counts what would happen
    local n=$START t name side dir pre label
    TODO=0; DONE=0; MISSING=0; PROBLEMS=0
    echo
    bold "  #   folder                  created               float                          face"
    while IFS="$TAB" read -r t name; do
        [ -n "$name" ] || continue
        if skipped "$name"; then printf '  -   %-22s  %s   (left out)\n' "$name" "$(when "$t")"; continue; fi
        label=""
        for side in float face; do
            if [ $side = float ]; then dir="$FLOAT"; pre="255_${n}_"; else dir="$FACE"; pre="${n}_"; fi
            check_one "$dir" "$pre" "$name"
            case $ACTION in
                rename)   label="$label$(pad "→ $pre$name" 31)"; TODO=$((TODO + 1)) ;;
                done)     label="$label$(pad "✓ $pre$name" 31)"; DONE=$((DONE + 1)) ;;
                leftover) label="$label$(pad "! both $name and $pre$name" 31)"; PROBLEMS=$((PROBLEMS + 1)) ;;
                missing)  label="$label$(pad "? no $name" 31)"; MISSING=$((MISSING + 1)) ;;
                clash)    label="$label$(pad "! $pre$name isn't a folder" 31)"; PROBLEMS=$((PROBLEMS + 1)) ;;
            esac
        done
        printf '  %-3s %-22s  %s   %s\n' "$n" "$name" "$(when "$t")" "$label"
        n=$((n + 1))
    done <<EOF
$ALL
EOF
    echo
    say "  → will be renamed: $TODO    ✓ already numbered: $DONE    ? not in that folder: $MISSING    ! left alone: $PROBLEMS"
}

apply_plan() {
    local n=$START t name side dir pre undo ok=0 bad=0
    undo="$HERE/number-folders-undo-$(date +%Y%m%d-%H%M%S).sh"
    printf '#!/bin/bash\n# puts back the folder names number-folders.sh changed on %s\n' "$(date)" > "$undo"
    chmod +x "$undo"
    while IFS="$TAB" read -r t name; do
        [ -n "$name" ] || continue
        skipped "$name" && continue
        for side in float face; do
            if [ $side = float ]; then dir="$FLOAT"; pre="255_${n}_"; else dir="$FACE"; pre="${n}_"; fi
            check_one "$dir" "$pre" "$name"
            [ "$ACTION" = rename ] || continue
            if mv -n "$dir/$name" "$dir/$pre$name" && [ -d "$dir/$pre$name" ]; then
                printf 'mv -n %q %q\n' "$dir/$pre$name" "$dir/$name" >> "$undo"; ok=$((ok + 1))
            else
                warn "  couldn't rename $dir/$name"; bad=$((bad + 1))
            fi
        done
        n=$((n + 1))
    done <<EOF
$ALL
EOF
    echo
    if [ "$bad" -eq 0 ]; then bold "Renamed $ok folder(s)."; else bold "Renamed $ok folder(s); $bad failed (see above)."; fi
    say "To undo: $undo"
}

# ---------------------------------------------------------------- the steps
echo
bold "Number float / face folders by the source folders' creation dates"
echo
ask_folder "1. Source folder (the originals, e.g. a/ holding b … z)"
SRC="$REPLY_DIR"
collect
if [ -z "$ALL" ]; then warn "No subfolders with images in $SRC."; finish 1; fi
say "   $(printf '%s\n' "$ALL" | grep -c .) subfolders with images"

guess() { [ -d "$SRC$1" ] && printf '%s' "$SRC$1"; }
ask_folder "2. Float folder (its subfolders get 255_<n>_)" "$(guess float)"
FLOAT="$REPLY_DIR"
ask_folder "3. Face folder (its subfolders get <n>_)" "$(guess face)"
FACE="$REPLY_DIR"
[ "$FLOAT" != "$FACE" ] || { warn "Float and face are the same folder."; finish 1; }

while :; do
    read -r -p "4. First number [Enter: 24] " START || finish 1
    START="${START:-24}"
    case "$START" in ''|*[!0-9]*) warn "   a whole number, please" ;; *) break ;; esac
done

SKIPS=()
while :; do
    show_plan
    echo
    say "Leave any out (e.g. the matte folder)? Type their names, separated by commas."
    read -r -e -p "Or press Enter to go on: " ans || finish 1
    [ -z "$ans" ] && break
    IFS=',' read -r -a more <<< "$ans"
    for s in "${more[@]}"; do
        s="$(clean_path "$s")"; s="${s##*/}"
        [ -n "$s" ] || continue
        if printf '%s\n' "$ALL" | cut -f2 | grep -qxF -- "$s"; then SKIPS+=("$s"); else warn "  no folder called $s in the list"; fi
    done
done

if [ "$TODO" -eq 0 ]; then
    bold "Nothing to rename."
    finish 0
fi
echo
read -r -p "Rename these $TODO folder(s) now? [y/N] " yn || finish 1
case "$yn" in
    y|Y|yes|YES) apply_plan ;;
    *) say "Nothing changed." ;;
esac
finish 0
