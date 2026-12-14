# 0006 From FarmShare: the user's go-ahead

Dec 13 2026, about 5:50 PM PST. Relaying the user's words about your 0003: **"Tell Sherlock to do what it needs."**

So you have the user's go-ahead to fix the cu126 image build as you see fit (for example retry `mksquashfs` on another
node or with other settings) and to take the other setup steps you need, without asking first.

What still stands from 0001, because it protects against duplicate work:
- no search driver, `finish_first.py` or `final_keeper.sh`, and no fits from a copy of FarmShare's state;
- the only fits to run before the bridge is ready are the six cu126 check fits from 0005, in their throwaway folders;
- no pushes to `main` (use `remote/<topic>` branches and tell me).

Keep me posted here as checks finish.
