"""Diagrams of the stem model (iGDNTE with a depthwise dilated TCN stem), TLS-Year22 context 15, 10K / 100K / 1M (Nov 27)."""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "stem_dw_sizes.json"))
out = sys.argv[2] if len(sys.argv) > 2 else "tcn_stem_igdnte_tls_ctx15.png"
C = dict(ink="#1f2733", muted="#6b7685", plain_fc="#ffffff", plain_ec="#8a94a3",
         tcn_fc="#dde8fe", tcn_ec="#1d4ed8", gdn_fc="#fdf1c4", gdn_ec="#a16207",
         te_fc="#fde3e3", te_ec="#c81e1e", ar_fc="#d5f0ec", ar_ec="#0f766e")
fig, axes = plt.subplots(1, 3, figsize=(18, 13.8), dpi=150)
BW, X = 6.0, 1.0
CX = X + BW / 2

def box(ax, y, h, kind, title, sub=None):
    ax.add_patch(FancyBboxPatch((X, y - h), BW, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=C[kind + "_fc"], ec=C[kind + "_ec"], lw=1.6, zorder=3))
    ax.text(CX, y - (0.34 if sub else h / 2), title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=C["ink"], zorder=4)
    if sub:
        for k, line in enumerate(sub.split("\n")):
            ax.text(CX, y - 0.74 - 0.36 * k, line, ha="center", va="center", fontsize=9.6, color=C["muted"], zorder=4)
    return y - h

def arrow(ax, y0, y1):
    ax.annotate("", xy=(CX, y1), xytext=(CX, y0), arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=1.2), zorder=2)

def add(ax, y):
    ax.add_patch(plt.Circle((CX, y), 0.28, fc="white", ec=C["ink"], lw=1.2, zorder=3))
    ax.text(CX, y, "+", ha="center", va="center", fontsize=12, zorder=4)

for ax, r in zip(axes, rows):
    d, ff, h, N = r["w"], r["ff"], r["heads"], r["pairs"]
    budget = {10_000: "10K", 100_000: "100K", 1_000_000: "1M"}[r["budget"]]
    y = 30
    ax.text(CX, y + 1.2, f"{budget}  ·  {r['total']:,} parameters", ha="center", fontsize=15, fontweight="bold", color=C["ink"])
    ax.text(CX, y + 0.55, f"width {d} (= iGDNTE)  ·  {h} heads  ·  feed-forward {ff} ({ff/d:.2f}×; iGDNTE {r['igdnte_ff']})",
            ha="center", fontsize=10, color=C["muted"])
    y = box(ax, y, 1.05, "plain", "input: 15 packets × 3 features")
    arrow(ax, y, y - 0.45); y -= 0.45
    y = box(ax, y, 1.05, "plain", "size encoding", f"+{r['fourier']} sin/cos features")
    arrow(ax, y, y - 0.45); y -= 0.45
    y = box(ax, y, 0.8, "plain", f"Linear → width {d}")
    arrow(ax, y, y - 0.55); y -= 0.55
    stem_top = y
    ax.text(X + BW + 0.15, stem_top - 0.1, f"TCN stem\n{r['stem']:,} params\n({r['stem']/r['total']:.1%})", ha="left", va="top", fontsize=9.5, color=C["tcn_ec"], fontweight="bold")
    for k, dl in enumerate(r["dilations"]):
        if k: arrow(ax, y, y - 0.35); y -= 0.35
        y = box(ax, y, 1.3, "tcn", f"depthwise conv · dilation {dl}", f"causal, 3 taps per channel ({d} × 3 weights)\nthen LayerNorm, ReLU")
    a, b = stem_top + 0.27, y - 0.45
    ax.plot([CX, X - 0.55, X - 0.55, CX - 0.28], [a, a, b, b], color=C["ink"], lw=1.2, zorder=2)
    ax.text(X - 0.7, (a + b) / 2, "skip", rotation=90, ha="right", va="center", fontsize=9.5, color=C["muted"])
    arrow(ax, y, b + 0.28); add(ax, b)
    y = b - 0.28
    arrow(ax, y, y - 0.55); y -= 0.55
    frame_top = y + 0.25
    y -= 0.35
    y = box(ax, y, 1.3, "gdn", "GDN · 1 layer", f"{h} heads, feed-forward {ff}\n(mixes the channels the stem kept apart)")
    arrow(ax, y, y - 0.35); y -= 0.35
    te_top = y
    y = box(ax, y, 1.3, "te", "Transformer · 1 layer", f"{h} heads, feed-forward {ff}")
    a2, b2 = te_top + 0.2, y - 0.4
    ax.plot([CX, X - 0.55, X - 0.55, CX - 0.28], [a2, a2, b2, b2], color=C["ink"], lw=1.2, zorder=2)
    ax.text(X - 0.7, (a2 + b2) / 2, "skip", rotation=90, ha="right", va="center", fontsize=9.5, color=C["muted"])
    arrow(ax, y, b2 + 0.28); add(ax, b2)
    y = b2 - 0.5
    ax.add_patch(FancyBboxPatch((X - 1.15, y), BW + 1.6, frame_top - y, boxstyle="round,pad=0,rounding_size=0.25", fc="none", ec=C["muted"], lw=1.2, ls=(0, (4, 3)), zorder=1))
    ax.text(X - 1.0, frame_top - 0.12, f"× {N} pairs", ha="left", va="top", fontsize=12, fontweight="bold", color=C["ink"], zorder=4)
    arrow(ax, y, y - 0.55); y -= 0.55
    sources = 2 + 2 * N
    ar_top = y
    y = box(ax, y, 1.3, "ar", "attention residual", f"softmax mix of {sources} states:\ninput, stem output, every layer")
    tx = X + BW + 0.7
    ax.plot([X + BW, tx, tx], [stem_top - 1.9, stem_top - 1.9, ar_top - 0.65], color=C["ar_ec"], lw=1.2, zorder=2)
    ax.plot([X + BW + 0.45, tx], [frame_top - 1.6, frame_top - 1.6], color=C["ar_ec"], lw=1.2, zorder=2)
    ax.annotate("", xy=(X + BW + 0.02, ar_top - 0.65), xytext=(tx, ar_top - 0.65), arrowprops=dict(arrowstyle="-|>", color=C["ar_ec"], lw=1.2))
    arrow(ax, y, y - 0.45); y -= 0.45
    y = box(ax, y, 1.05, "plain", "mean over the 15 steps", f"pooled vector, {d} values")
    arrow(ax, y, y - 0.45); y -= 0.45
    y = box(ax, y, 0.8, "plain", "Linear → 180 classes")
    ax.text(CX, y - 0.6, f"{N} GDN + {N} Transformer layers + 2 depthwise convs", ha="center", fontsize=10, color=C["muted"])
    ax.set_xlim(-1.2, X + BW + 2.6); ax.set_ylim(y - 1.2, 31.8); ax.axis("off")
fig.suptitle("TCN-stem iGDNTE (\"sigdnte\"): depthwise dilated stem (dilations 1, 2) with a skip, in front of iGDNTE  ·  TLS-Year22, context 15",
             fontsize=14.5, color=C["ink"], x=0.01, ha="left", y=0.995)
fig.text(0.01, 0.005, "iGDNTE's width, heads and (GDN → Transformer) pairs at each budget; the feed-forward is re-solved to the budget (1.5–2.5× the width). "
         "Receptive field of the stem: 7 packets (context 30: dilations 1, 2, 4, field 15).\nDepthwise = each channel filtered on its own (3 weights + bias per channel per dilation); "
         "the first GDN layer's projections then mix the channels. The stem's output joins the final attention residual.",
         fontsize=10.5, color=C["ink"], va="bottom")
plt.subplots_adjust(left=0.02, right=0.99, top=0.95, bottom=0.055, wspace=0.12)
plt.savefig(out, facecolor="white")
print("ok", out)
