"""Fill results/final_architectures.template.html with results/final_architectures.json -> final_architectures.html.
Run after slurm/final_architectures.py: .venv/bin/python slurm/final_architectures_page.py"""
import json
import math
from pathlib import Path

results = Path(__file__).resolve().parents[1] / "results"
rows = json.loads((results / "final_architectures.json").read_text())
for row in rows:
    if "attnres_every" not in row:  # Interleaved rows carry their own (Nov 25 evening: 0, one closing residual instead).
        row["attnres_every"] = 3 if "te" in row["stages"] else 0

# PROPOSED, DESIGN ONLY (user, Nov 25: "design a new GDNTETCN architecture that is more similar to Kimi K3's architecture
# with the RNNs spaced throughout ... draw an image of what it would look like on the final architectures page, but do
# not start any experiments yet"; then "Can you draw it out without TCN?"). Nothing here is in tetcn.py: no model code,
# no specs, no queue entries. Details: final_experiments.md, entries "Nov 25 1:20 AM PST" and "Nov 25 1:50 AM PST".
# One repeat: (3 GDN layers -> 1 Transformer layer) x 3 -> attention residual [-> TCN], the layers of the GDN hybrids in
# Kimi K3's order (K3 report, arXiv 2607.24653, sections 2.1 and 2.2).
#   With the TCN (iGDNTETCN, iGDNcTETCN): the GDN hybrids' solved sizes (repeats, width, heads, feed-forward); + 4 x width
#     parameters per repeat, because each of the three GDN groups ends in its own LayerNorm (3 x 2 x width against one
#     2 x width for the single GDN stage).
#   Without the TCN (iGDNTE, iGDNcTE): the 4 TCN blocks and their skip are dropped and the width is solved again to the
#     same budget, by the rule of final_model in parts/p10_studies.py (width steps of 2 below 16 and 4 above, 2 heads when
#     the width is not a multiple of 4, feed-forward between 3x and 5x the width, nearest 4x among candidates within 1%).
GDN_EXPAND_V, GDN_CONV, TCN_KERNEL = 2, 4, 3  # As in parts/p5_models.py.


def count(row, width, feedforward, heads, tcn_blocks, group_norms):
    """Parameters of a stacked GDN hybrid with 3 Transformer layers and 9 GDN layers per repeat (the terms of
    parameter_count_formula in parts/p5_models.py); group_norms = LayerNorms closing GDN groups (1 now, 3 interleaved)."""
    d, f, h, e = width, feedforward, heads, GDN_EXPAND_V
    mixer = 2 * d * d + 2 * e * d * d + 2 * d * h + 2 * h + (2 * d + e * d) * GDN_CONV + e * (d // h) + e * d * d
    gdn_layer = mixer + 4 * d + 2 * d * f + f + d
    te_layer = 4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d
    tcn_block = 2 * (d * d * TCN_KERNEL + d) + 4 * d
    unit = 9 * gdn_layer + group_norms * 2 * d + 3 * te_layer + 2 * d + 2 * d + tcn_blocks * tcn_block  # + closing norm + attention residual
    return (row["features"] + row["fourier_inputs"]) * d + d + row["repeats"] * unit + d * row["classes"] + row["classes"]


def solve_without_tcn(row):
    """Width, heads, feed-forward and parameters of the interleaved model without TCN nearest the row's target."""
    best, width = None, 0
    while width < 4096:
        width += 2 if width < 16 else 4
        heads = 4 if width % 4 == 0 else 2
        smallest = None
        for feedforward in range(3 * width, 5 * width + 1, 2):
            parameters = count(row, width, feedforward, heads, 0, 3)
            key = (round(abs(math.log(parameters / row["target"])), 2), abs(feedforward - 4 * width))
            if best is None or key < best[0]:
                best = (key, width, heads, feedforward, parameters)
            smallest = parameters if smallest is None else min(smallest, parameters)
        if smallest > 2 * row["target"]:
            break
    return best[1:]


NAMES = {"gdntetcn+te+tcn": "GDNTETCN", "causal_gdntetcn+te+tcn": "GDNcTETCN"}
WITH_TCN = {"gdntetcn+te+tcn": "proposed_igdntetcn", "causal_gdntetcn+te+tcn": "proposed_causal_igdntetcn"}
for row in list(rows):
    if row["model"] not in WITH_TCN:
        continue
    groups = row["te_layers"]  # One Transformer layer per group: 3 groups.
    assert row["gdn_layers"] == 3 * groups == 9 and row["stages"] == ["gdn", "te", "tcn"] and row["tcn_blocks"] == 4, row
    # The terms above must reproduce the solved GDN hybrid exactly before they are used for anything new.
    assert count(row, row["width"], row["feedforward"], row["heads"], 4, 1) == row["parameters"], row
    shared = {"proposed": True, "twin": row["model"], "groups": groups, "gdn_layers": row["gdn_layers"] // groups, "te_layers": 1}
    parameters = count(row, row["width"], row["feedforward"], row["heads"], 4, 3)
    assert parameters == row["parameters"] + 4 * row["width"] * row["repeats"]
    rows.append({**row, **shared, "model": WITH_TCN[row["model"]], "stages": ["gdn", "te"] * groups + ["tcn"], "parameters": parameters,
                 "size_note": f"{parameters - row['parameters']:,} parameters more than {NAMES[row['model']]} at the same width."})

template = (results / "final_architectures.template.html").read_text()
assert template.count("/*DATA*/") == 1
(results / "final_architectures.html").write_text(template.replace("/*DATA*/", json.dumps(rows, separators=(",", ":"))))
print("wrote", results / "final_architectures.html", len(rows), "rows,", sum(1 for row in rows if row.get("proposed")), "of them proposed")
# Nov 25 (~6:30 PM PST): iGDNTE was redesigned (one GDN -> one TE per repeat, one closing attention residual), so the drawn
# first-design sizes no longer match the real model; the check that the proposed rows' TCN-free sizes equal iGDNTE's was
# dropped. The count() check above still ties the proposed rows to GDNTETCN's solved sizes.
