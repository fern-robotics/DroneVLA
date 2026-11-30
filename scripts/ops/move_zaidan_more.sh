#!/usr/bin/env bash
set -uo pipefail
SRC=/home/digilab/zaidan_skripsi
DST=/mnt/data/zaidan_backup
LOG=/mnt/data/zaidan_more.log
mkdir -p "$DST"
: > "$LOG"
# Wait for the initial 39 GB zip copy.
while pgrep -f "[r]sync.*Dataset3_Filtered.zip" >/dev/null; do sleep 30; done
if [ -f "$SRC/Dataset3_Filtered.zip" ] && [ -f "$DST/Dataset3_Filtered.zip" ]; then
  a=$(sha256sum "$SRC/Dataset3_Filtered.zip" | cut -d' ' -f1)
  b=$(sha256sum "$DST/Dataset3_Filtered.zip" | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then
    rm -f "$SRC/Dataset3_Filtered.zip"
    echo "verified+removed Dataset3_Filtered.zip" >> "$LOG"
  else
    echo "CHECKSUM_FAIL Dataset3_Filtered.zip" >> "$LOG"; exit 1
  fi
fi
checksum_tree(){
  (cd "$1" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum)
}
move_item(){
  local item=$1; local s=$SRC/$item; local d=$DST/$item
  [ -e "$s" ] || { echo "MISSING $item" >> "$LOG"; return 0; }
  echo "COPY $item" >> "$LOG"
  if ! rsync -a --info=progress2 "$s" "$DST/" >> "$LOG" 2>&1; then
    echo "RSYNC_FAIL $item" >> "$LOG"; exit 1
  fi
  echo "VERIFY $item" >> "$LOG"
  if [ -d "$s" ]; then
    checksum_tree "$s" > /tmp/zaidan_src.sha
    checksum_tree "$d" > /tmp/zaidan_dst.sha
  else
    sha256sum "$s" | sed "s#$s#.#" > /tmp/zaidan_src.sha
    sha256sum "$d" | sed "s#$d#.#" > /tmp/zaidan_dst.sha
  fi
  if ! diff -q /tmp/zaidan_src.sha /tmp/zaidan_dst.sha >/dev/null; then
    echo "CHECKSUM_FAIL $item" >> "$LOG"; exit 1
  fi
  rm -rf -- "$s"
  echo "VERIFIED+REMOVED $item" >> "$LOG"
}
for item in Dataset3_Filtered Dataset2 Dataset3 runs_fasterrcnn RetinexNet; do
  move_item "$item"
done
echo ZAIDAN_MOVE_DONE | tee -a "$LOG"
