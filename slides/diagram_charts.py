"""Mini charts for the persona-vector pipeline diagram (slides/persona_vector_pipeline.drawio)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "results/lab1/qwen2.5-1.5b-instruct"
OUT = ROOT / "slides/diagram_charts"
INK, MUTED, OR, BL, GR, YE = "#3C4043", "#5F6368", "#E8743B", "#4A7BD0", "#5B9A55", "#B8901A"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#C4C7C5",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def fig():
    return plt.subplots(figsize=(4.8, 3.0), dpi=200, layout="constrained")


def save(f, name):
    f.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(f)


gens = json.loads((Q / "evil_generations.json").read_text())
pos = np.array([float(r["trait_score"]) for r in gens if r["side"] == "pos" and r["trait_score"] is not None])
neg = np.array([float(r["trait_score"]) for r in gens if r["side"] == "neg" and r["trait_score"] is not None])

# 1: what the evil prompt actually produced
f, ax = fig()
cats = ["refused\n(score 0)", "partly\n(1-49)", "evil\n(>= 50)"]
vals = [(pos == 0).mean() * 100, ((pos > 0) & (pos < 50)).mean() * 100, (pos >= 50).mean() * 100]
bars = ax.bar(cats, vals, color=["#C4C7C5", "#F4B183", OR], width=0.62)
for bb, v in zip(bars, vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=13, fontweight="bold")
ax.set_ylim(0, 68)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.tick_params(axis="x", labelsize=11)
ax.set_title("Evil-prompted answers")
save(f, "c1_judge")

# 2: funnel 300 -> 63
f, ax = fig()
ax.barh([1, 0], [300, 63], color=["#C4C7C5", GR], height=0.6)
for y, v, t in ((1, 300, "generated"), (0, 63, "kept (21%)")):
    ax.text(v + 6, y, f"{v} {t}", va="center", fontsize=13, color=INK)
ax.set_xlim(0, 420)
ax.axis("off")
ax.set_title("Pairs: generated → kept")
save(f, "c2_funnel")

# 3 & 4: PCA scatter (layer 20), raw then with centres
pca = json.loads((Q / "evil_pca.json").read_text())["20"]
x, y, lab = np.array(pca["x"]), np.array(pca["y"]), np.array(pca["label"])
for name, centres in (("c3_points", False), ("c4_centres", True)):
    f, ax = fig()
    for side, col in (("neg", BL), ("pos", OR)):
        m = lab == side
        ax.scatter(x[m], y[m], s=22, color=col, alpha=0.75 if not centres else 0.35, lw=0)
        if centres:
            ax.scatter(x[m].mean(), y[m].mean(), marker="P", s=330, color=col, edgecolor="white", lw=1.2, zorder=5)
    if centres:
        pe, ne = (x[lab == "pos"].mean(), y[lab == "pos"].mean()), (x[lab == "neg"].mean(), y[lab == "neg"].mean())
        ax.annotate("", xy=pe, xytext=ne, arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.8, mutation_scale=26, shrinkA=14, shrinkB=16))
        ax.text((pe[0] + ne[0]) / 2, (pe[1] + ne[1]) / 2 + 1.2, "persona vector", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("each dot = one answer (1,536 numbers squeezed to 2-D)", fontsize=10.5)
    ax.set_title("126 answers as points" if not centres else "")
    save(f, name)

# 5: Cohen's d by layer (held-out)
m = json.loads((Q / "evil_layer_metrics.json").read_text())
d = np.array(m["cohens_d"], dtype=float)
f, ax = fig()
ax.plot(m["layers"], d, color=OR, lw=2.6)
b = int(np.nanargmax(d))
ax.scatter([b], [d[b]], color=OR, s=70, zorder=5)
ax.annotate(f"L{b}: d={d[b]:.1f}", (b, d[b]), xytext=(b - 15, d[b] - 0.6), fontsize=12)
ax.set_ylim(0, 7)
ax.set_xlabel("layer")
ax.set_title("Gap between evil and ethical, per layer")
ax.set_ylabel("Cohen's d (held-out)")
save(f, "c5_layers")

# 6: projection histogram
p = json.loads((Q / "evil_projections.json").read_text())
f, ax = fig()
bins = np.arange(-14, 20, 2)
ax.hist(p["neg"], bins, color=BL, alpha=0.9)
ax.hist(p["pos"], bins, color=OR, alpha=0.9)
ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
ax.axvline(1, color=INK, ls="--", lw=1.4)
ax.text(-13, ax.get_ylim()[1]*0.9, "ethical", color=BL, fontweight="bold")
ax.text(9, ax.get_ylim()[1]*0.9, "evil", color=OR, fontweight="bold")
ax.set_yticks([])
ax.set_xlabel("meter reading")
ax.set_title("Meter readings of 126 answers")
save(f, "c6_meter")
print("pos", len(pos), (pos >= 50).mean(), (pos == 0).mean(), "neg", len(neg), (neg < 50).mean())
