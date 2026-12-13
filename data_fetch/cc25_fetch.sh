#!/bin/bash
# Download CC25 archives and verify md5 against the Zenodo manifest.
cd "${TETCN_DATA:-/scratch/users/azq/tetcn_data}/cc25"
for d in ipflow periodic; do
  while read key size checksum url; do
    out=$d/$key
    if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then echo "exists $out"; else
      curl -sS -L --retry 5 -C - -o "$out.part" "$url" && mv "$out.part" "$out"; fi
    got=$(md5sum "$out" | cut -d' ' -f1)
    [ "md5:$got" = "$checksum" ] && echo "OK $out" || echo "MD5 MISMATCH $out"
  done < $d/manifest.txt
done
