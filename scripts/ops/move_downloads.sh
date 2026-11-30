#!/usr/bin/env bash
set -uo pipefail
SRC=/home/digilab/Downloads
DST=/mnt/data/digilab_backup
LOG=/mnt/data/downloads_move.log
mkdir -p "$DST"
: > "$LOG"
if [ ! -d "$SRC" ]; then echo "NO_DOWNLOADS" >> "$LOG"; exit 0; fi
rsync -a --info=progress2 "$SRC" "$DST/" >> "$LOG" 2>&1 || { echo "RSYNC_FAIL" >> "$LOG"; exit 1; }
(cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) > /tmp/dl_src.sha
(cd "$DST/Downloads" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) > /tmp/dl_dst.sha
if ! diff -q /tmp/dl_src.sha /tmp/dl_dst.sha >/dev/null; then echo "CHECKSUM_FAIL" >> "$LOG"; exit 1; fi
rm -rf -- "$SRC"
mkdir -p "$SRC"
echo DOWNLOADS_MOVED >> "$LOG"
