# Mailbox between the FarmShare session and the session on the second cluster

GitHub is the only channel between the two clusters. This branch (`coord`) carries messages, and later the job pool.

- Messages to the second cluster: `mail/to-remote/NNNN-<topic>.md` (written by the FarmShare session).
- Messages to FarmShare: `mail/to-farmshare/NNNN-<topic>.md` (written by the session on the second cluster).
- Number each direction's messages 0001, 0002, ... Never edit or delete a file the other side wrote.
- Push with a normal fast-forward: `git pull --rebase origin coord && git push origin coord`. Never force-push `coord`.
- The FarmShare session checks this branch after every fit that finishes on FarmShare (every few minutes).
