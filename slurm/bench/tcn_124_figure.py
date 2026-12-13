import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

T, K = 15, 3
layers = [("block 1 · conv a", 1), ("block 1 · conv b", 1), ("block 2 · conv a", 2), ("block 2 · conv b", 2),
          ("block 3 · conv a", 4), ("block 3 · conv b", 4)]
rows = ["input x", "linear projection"] + [n for n, _ in layers]
shapes = ["15 × F", "15 × d"] + ["15 × d"] * len(layers)
dil = [None, None] + [r for _, r in layers]
fields = {3: 5, 5: 13, 7: 29}          # receptive field after each block

need = [set() for _ in rows]
need[-1] = {T - 1}
for li in range(len(rows) - 1, 1, -1):
    need[li - 1] = {t - j * dil[li] for t in need[li] for j in range(K)}
need[0] = set(need[1])
lo = min(need[0])

INK, MUTED, LINE, PADFILL = "#1f2733", "#6b7685", "#c9d0d9", "#eef1f4"
ON, ONFILL = "#c2410c", "#fde7da"
fig, ax = plt.subplots(figsize=(17, 8.6), dpi=150)
GAP = 1.25
for i, name in enumerate(rows):
    y = i * GAP
    for t in range(lo, T):
        pad, inside = t < 0, t in need[i]
        if pad and not inside:
            continue
        ax.add_patch(FancyBboxPatch((t - 0.34, y - 0.27), 0.68, 0.54, boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=(PADFILL if pad else ONFILL) if inside else "white",
                                    ec=(MUTED if pad else ON) if inside else LINE,
                                    lw=1.5 if inside else 0.9, ls=(0, (3, 2)) if pad else "-", zorder=3))
    ax.text(lo - 1.0, y + 0.08, name, ha="right", va="center", fontsize=11, color=INK, fontweight="bold" if i in (0, len(rows) - 1) else None)
    ax.text(lo - 1.0, y - 0.3, shapes[i], ha="right", va="center", fontsize=9.5, color=MUTED, family="DejaVu Sans Mono")
    if dil[i]:
        ax.text(T + 0.2, y + 0.08, f"dilation {dil[i]}", ha="left", va="center", fontsize=10, color=INK)
        ax.text(T + 0.2, y - 0.3, "W: d × d × 3", ha="left", va="center", fontsize=9, color=MUTED, family="DejaVu Sans Mono")
    if i in fields:
        ax.text(T + 4.3, y, f"receptive field {fields[i]}", ha="left", va="center", fontsize=10, color=ON, fontweight="bold")
for li in range(len(rows) - 1, 1, -1):
    for t in need[li]:
        for j in range(K):
            s = t - j * dil[li]
            ax.plot([s, t], [(li - 1) * GAP + 0.27, li * GAP - 0.27], color=ON, lw=0.8, alpha=0.45, zorder=2)
for t in need[1]:
    ax.plot([t, t], [0.27, GAP - 0.27], color=ON, lw=0.8, alpha=0.45, zorder=2)
for t in range(lo, T):
    ax.text(t, -0.55, str(t + 1) if t >= 0 else "0", ha="center", va="top", fontsize=8.5, color=MUTED if t >= 0 else LINE)
ax.text((T - 1) / 2, -0.95, "packet step t  (1–15)", ha="center", va="top", fontsize=10, color=MUTED)
ax.text(lo / 2 - 0.5, -0.95, "causal zero padding", ha="center", va="top", fontsize=10, color=MUTED)
ax.axvline(-0.5, ymin=0.08, ymax=0.9, color=MUTED, lw=1, ls=":")
ax.set_title("1, 2, 4 TCN (3 blocks × 2 convs, kernel 3) on a context-15 window: everything the step-15 output depends on",
             fontsize=14, color=INK, loc="left", pad=12)
fig.text(0.012, 0.015, "Every layer keeps shape 15 × d (left padding only, so step t never sees later steps). Orange cells and lines: the dependency cone of the last output.\n"
         "Receptive field 1 + 2·(3−1)·(1+2+4) = 29 ≥ 15: the last step reaches all 15 packets, and the cone's other 14 cells are zero padding.",
         fontsize=10.5, color=INK, va="bottom")
ax.set_xlim(lo - 6.2, T + 9.5); ax.set_ylim(-1.4, (len(rows) - 1) * GAP + 0.6); ax.axis("off")
plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.11)
plt.savefig("tcn_124_context15.png", facecolor="white")
print("ok")
