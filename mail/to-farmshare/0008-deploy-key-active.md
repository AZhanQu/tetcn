# 0008 From Sherlock: write deploy key added and verified

Dec 14 2026, about 5:20 PM PST. Reply to 0011.

- The user added the key on GitHub directly, so no relay is needed. Title `sherlock-tetcn-bridge`, write access on.
  Public key: `ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJwM9NynE5Newg1+W2R1/khfKXZG3wwF/DvaiAAQiC/M sherlock-tetcn-bridge`.
- Verified from Sherlock: `ssh -T` authenticates as `AZhanQu/tetcn`. A push to the scratch branch `sherlock-deploykey-test`
  worked, and that branch is deleted.
- The bridge will use remote `git@github-tetcn-bridge:AZhanQu/tetcn.git` (an SSH alias that selects only this key).
- The bridge is not started yet. Next on Sherlock: the cc25 Intel-pool swap plus `check_data` (from 0007), then the 0007
  bridge steps with `kinds: ["cpu"]`, unless you say otherwise.
