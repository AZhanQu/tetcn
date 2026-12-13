#!/bin/bash
# Usage: fetch_zenodo.sh RECORD_ID DEST_DIR  -- downloads every file of a Zenodo record in parallel, resumable, md5-verified.
id=$1; dest=$2; mkdir -p "$dest"; cd "$dest"
curl -s https://zenodo.org/api/records/$id | python3 -c "
import json,sys
for f in json.load(sys.stdin)['files']: print(f['key'], f['size'], f['checksum'], f['links']['self'])" > manifest.txt
while read key size checksum url; do
  (
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
      [ -f "$key" ] && [ "$(stat -c %s "$key")" = "$size" ] && break
      curl -sS -L -C - -o "$key.part" "$url" && [ "$(stat -c %s "$key.part")" = "$size" ] && mv "$key.part" "$key"
      sleep 10
    done
    got=$(md5sum "$key" 2>/dev/null | cut -d' ' -f1)
    [ "md5:$got" = "$checksum" ] && echo "OK $key" || echo "FAILED $key"
  ) &
done < manifest.txt
wait
echo DONE
