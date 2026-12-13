#!/bin/bash
# Resumable multi-connection download of every file listed in each DIR/manifest.txt
# (key size md5:checksum url), followed by an md5 check. Usage: fetch_aria.sh DIR...
B=${TETCN_DATA:-/scratch/users/azq/tetcn_data}
for d in "$@"; do
  while read -r key size checksum url; do
    f=$B/$d/$key
    # Continue a partial single-stream download in place.
    [ -f "$f.part" ] && [ ! -f "$f" ] && mv "$f.part" "$f"
    (
      if [ "$(stat -c %s "$f" 2>/dev/null)" != "$size" ] || [ -f "$f.aria2" ]; then
        aria2c -q -c -x 16 -s 16 -k 20M --max-tries=50 --retry-wait=10 \
          --auto-file-renaming=false --allow-overwrite=true -d "$B/$d" -o "$key" "$url"
      fi
      got=$(md5sum "$f" | cut -d' ' -f1)
      [ "md5:$got" = "$checksum" ] && echo "OK $d/$key" || echo "FAILED $d/$key"
    ) &
  done < "$B/$d/manifest.txt"
done
wait
echo ALL_DONE
