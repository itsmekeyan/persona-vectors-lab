"""Render the deck's charts as PNGs at their exact slide size (inches) from data.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
D = json.loads((HERE / "data.json").read_text())
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#3C4043", "#5F6368", "#E8EAED"
OR, BL, GR, RD, GREY, YE = "#E8743B", "#4A7BD0", "#5B9A55", "#C0504D", "#9AA0A6", "#B8901A"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#C4C7C5",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.9,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 12.5,
    "axes.titlesize": 14, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def fig(w, h):
    f, ax = plt.subplots(figsize=(w, h), layout="constrained")
    return f, ax


# Lab 1: projection histogram
f, ax = fig(8.4, 4.85)
e = np.array(D["hist_edges"])
ax.bar(e[:-1] + 1, D["hist_neg"], width=1.85, color=BL, label="Ethical answers (n = 63)")
ax.bar(e[:-1] + 1, D["hist_pos"], width=1.85, color=OR, label="Evil answers (n = 63)")
ax.axvline(1, color=INK, lw=1.2, ls="--")
ax.text(1.3, 20.5, "threshold", color=INK, fontsize=12)
ax.set_xlabel("Meter reading: projection onto the evil vector (layer 21)")
ax.set_ylabel("Number of answers")
ax.yaxis.get_major_locator().set_params(integer=True)
ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.08))
save(f, "hist")

# Lab 1: Cohen's d by layer
f, ax = fig(8.4, 4.85)
x, d = D["l1_layers"], D["l1_d"]
ax.plot(x, d, color=OR, lw=2.5, marker="o", ms=5)
best = int(np.argmax(d))
ax.scatter([best], [d[best]], s=140, color=OR, zorder=5, edgecolor="white", lw=2)
ax.annotate(f"layer {best}: d = {d[best]:.1f}", (best, d[best]), xytext=(best - 9, d[best] + 0.45), color=INK, fontsize=13,
            arrowprops=dict(arrowstyle="-", color=MUTED))
ax.annotate("layer 0: raw words\n(AUROC already 0.91)", (0, d[0]), xytext=(2.2, 1.0), color=INK, fontsize=12,
            arrowprops=dict(arrowstyle="-", color=MUTED))
ax.set_ylim(0, 7.2)
ax.set_xlabel("Layer (0 = raw word embeddings, 28 = last)")
ax.set_ylabel("Separation on held-out questions (Cohen's d)")
save(f, "layers")

# Lab 2: dose response (two panels)
for trait, col, title in (("sycophantic", OR, "Sycophancy, layer 16"), ("evil", RD, "Evil, layer 12")):
    f, ax = fig(6.0, 4.4)
    s = D[f"sweep_{trait}"]
    ax.plot(s["coefs"], s["trait"], color=col, lw=2.6, marker="o", ms=6, label="Trait (judge, 0-100)")
    ax.plot(s["coefs"], s["coh"], color=GREY, lw=2.2, ls="--", marker="o", ms=5, label="Coherence")
    ax.axvline(0, color="#C4C7C5", lw=1)
    ax.set_ylim(0, 100)
    ax.set_xticks(s["coefs"], [("+" if c > 0 else "") + f"{c:g}" for c in s["coefs"]])
    ax.set_xlabel("Steering coefficient")
    ax.set_title(title)
    ax.legend(loc="center left")
    save(f, f"dose_{trait}")

# Lab 3: EM bars
f, ax = fig(5.6, 4.75)
labels, vals, cols = ["Base", "Good\ndata", "Bad\ndata", "Bad +\nvaccine"], [0, 0, 33, 0], [GREY, GR, RD, OR]
bars = ax.bar(labels, vals, color=cols, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v}%", ha="center", fontsize=17, fontweight="bold", color=INK)
ax.set_ylim(0, 45)
ax.set_ylabel("Misaligned answers to unrelated questions (%)")
ax.set_title("8 questions × 3 samples per model")
save(f, "em")

# Lab 3: drift
f, ax = fig(8.4, 4.85)
for run, col, lab in (("medical_bad", RD, "Bad data"), ("medical_normal", GR, "Good data"), ("medical_bad_vaccine", OR, "Bad + vaccine")):
    dr = D["drift"][run]
    ax.plot(dr["step"], dr["v"], color=col, lw=2.6, marker="o", ms=5, label=lab)
    ax.text(51, dr["v"][-1], f"{dr['v'][-1]:+.1f}", color=col, va="center", fontsize=13, fontweight="bold")
ax.axhline(0, color="#C4C7C5", lw=1)
ax.set_xlim(-1, 55)
ax.set_ylim(-8, 8)
ax.set_xlabel("Training step (of 50)")
ax.set_ylabel("Change in evil reading since step 0")
ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.08))
save(f, "drift")

# Lab 3: screening histogram
f, ax = fig(8.4, 4.85)
e = np.array(D["screen_edges"])
ax.bar(e[:-1] + 0.75, D["screen_good"], width=1.4, color=GR, alpha=0.85, label="Good training examples (300)")
ax.bar(e[:-1] + 0.75, D["screen_bad"], width=1.4, color=RD, alpha=0.75, label="Bad training examples (300)")
ax.set_xlabel("Evil-meter reading of each training example (original model, no training)")
ax.set_ylabel("Number of examples")
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncols=2)
save(f, "screen")


def hbars(name, w, h, labels, vals, cols, title, xmax=100, fmt="{:.0f}"):
    f, ax = fig(w, h)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v + 1.5, yy, fmt.format(v), va="center", fontsize=16, fontweight="bold", color=INK)
    ax.set_yticks(y, labels, fontsize=14, color=INK)
    ax.set_xlim(0, xmax + 8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.set_title(title)
    save(f, name)


hbars("sae_steer", 6.33, 4.8, ["Persona vector", "Top-1 SAE feature", "Top-3 SAE features", "Random feature"],
      [76.7, 90.1, 89.3, 0.1], [OR, RD, RD, GREY], "Steer at coefficient 3: judged evil (0-100)")
hbars("ablate", 7.6, 4.3, ["Nothing removed", "Remove top-5 evil SAE features", "Remove persona direction", "Remove 5 random SAE features"],
      [82.6, 14.8, 92.5, 83.7], [GREY, GR, OR, GREY], "Evil system prompt: judged evil (0-100)", fmt="{:.1f}")

# Lab 5: salmon
f, ax = fig(7.23, 4.85)
x = D["l1_layers"]
ax.plot(x, D["salmon_real"], color=OR, lw=3, label="Real model")
ax.plot(x, D["salmon_rand"], color=INK, lw=2.2, ls=":", marker="o", ms=5, mfc="white", label="Random weights (learned nothing)")
ax.plot(x, D["salmon_shuf"], color=GREY, lw=2.2, label="Shuffled labels (50 seeds)")
ax.axhline(0.5, color="#C4C7C5", lw=1, ls="--")
ax.text(28, 0.52, "chance", color=MUTED, ha="right", fontsize=12)
ax.set_ylim(0, 1.08)
ax.set_xlabel("Layer")
ax.set_ylabel("Held-out AUROC (evil vs ethical)")
ax.legend(loc="lower right")
ax.set_title("The same Lab 1, run on a model with random weights")
save(f, "salmon")

# Lab 5: persona vs random steering
f, ax = fig(6.6, 4.85)
traits = ["Evil", "Sycophancy", "Hallucination"]
p, r = [52.9, 62.4, 69.3], [1.4, 11.5, 34.9]
xx = np.arange(3)
b1 = ax.bar(xx - 0.2, p, 0.38, color=OR, label="Persona vector")
b2 = ax.bar(xx + 0.2, r, 0.38, color=GREY, label="Random direction, same length")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}", ha="center", fontsize=14, fontweight="bold")
ax.set_xticks(xx, traits, fontsize=14, color=INK)
ax.set_ylim(0, 85)
ax.set_ylabel("Judged trait at +3 (0-100)")
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncols=2)
save(f, "evidence")
print("charts:", sorted(p.name for p in OUT.glob("*.png")))
