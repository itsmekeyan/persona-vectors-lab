"""Build slides/persona_vector_pipeline.drawio: one page per idea, slide-sized (1280 x 720).

Run: python3 slides/build_pipeline_drawio.py   (charts first: .venv/bin/python slides/diagram_charts.py)
"""
import base64
import html
from pathlib import Path

HERE = Path(__file__).resolve().parent
CH = HERE / "diagram_charts"

INK, MUTED, LINE, PANEL = "#3C4043", "#5F6368", "#DADCE0", "#F8F9FA"
OR, ORF, BL, BLF = "#E8743B", "#FCE5D6", "#4A7BD0", "#E3ECFA"
GR, GRF, YE, YEF, RD = "#5B9A55", "#E2F0DC", "#B8901A", "#FFF4CC", "#C0504D"

def lab(t):
    """HTML-escape the label (draw.io html=1), turn newlines into <br>, then XML-escape for the attribute."""
    return html.escape(html.escape(t).replace("\n", "<br>"))


STEPS = ["① Ask twice", "② Keep clean pairs", "③ Read inside", "④ Average", "⑤ Subtract", "⑥ Measure"]


class Page:
    def __init__(self, pid, name):
        self.pid, self.name, self.cells, self.n = pid, name, [], 0

    def _id(self):
        self.n += 1
        return f"{self.pid}-{self.n}"

    def box(self, x, y, w, h, text, fill="#FFFFFF", stroke=LINE, size=16, bold=True, color=INK, extra=""):
        i = self._id()
        style = (f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;"
                 f"fontSize={size};fontStyle={1 if bold else 0};fontColor={color};{extra}")
        self.cells.append(f'<mxCell id="{i}" value="{lab(text)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def ellipse(self, x, y, w, h, text, fill, stroke, size=16):
        return self.box(x, y, w, h, text, fill, stroke, size, extra="ellipse;strokeWidth=2;")

    def text(self, x, y, w, h, text, size=14, color=INK, bold=False, align="left", italic=False):
        i = self._id()
        style = (f"text;html=1;whiteSpace=wrap;align={align};verticalAlign=top;fontSize={size};fontColor={color};"
                 f"fontStyle={(1 if bold else 0) + (2 if italic else 0)};")
        self.cells.append(f'<mxCell id="{i}" value="{lab(text)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def arrow(self, src, dst, label="", color="#9AA0A6", width=2, dashed=False, size=13, extra=""):
        i = self._id()
        style = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeColor={color};"
                 f"strokeWidth={width};fontSize={size};fontColor={INK};labelBackgroundColor=#FFFFFF;"
                 f"{'dashed=1;' if dashed else ''}{extra}")
        self.cells.append(f'<mxCell id="{i}" value="{lab(label)}" style="{style}" edge="1" parent="1" '
                          f'source="{src}" target="{dst}"><mxGeometry relative="1" as="geometry"/></mxCell>')

    def line(self, x1, y1, x2, y2, color=INK, width=2, arrow=True, label="", dashed=False, size=12):
        i = self._id()
        style = (f"html=1;rounded=0;endArrow={'block' if arrow else 'none'};endFill=1;strokeColor={color};strokeWidth={width};"
                 f"fontSize={size};fontColor={INK};labelBackgroundColor=#FFFFFF;{'dashed=1;' if dashed else ''}")
        self.cells.append(f'<mxCell id="{i}" value="{lab(label)}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/></mxGeometry></mxCell>')

    def poly(self, pts, color=INK, width=1.5, arrow=True):
        i = self._id()
        style = f"html=1;rounded=1;endArrow={'block' if arrow else 'none'};endFill=1;strokeColor={color};strokeWidth={width};sketch=1;curveFitting=1;jiggle=1;"
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
        self.cells.append(f'<mxCell id="{i}" value="" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
                          f'<Array as="points">{mids}</Array></mxGeometry></mxCell>')

    def image(self, x, y, w, h, name):
        i = self._id()
        b64 = base64.b64encode((CH / f"{name}.png").read_bytes()).decode()
        style = f"shape=image;html=1;imageAspect=1;aspect=fixed;image=data:image/png,{b64};"
        self.cells.append(f'<mxCell id="{i}" value="" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def big(self, x, y, w, number, label, color=OR):
        self.text(x, y, w, 50, number, size=38, color=color, bold=True)
        self.text(x, y + 52, w, 50, label, size=14, color=MUTED)

    def header(self, title, subtitle, active):
        for k, s in enumerate(STEPS):
            on = k in active
            self.box(40 + k * 203, 20, 188, 34, s, fill=OR if on else "#FFFFFF", stroke=OR if on else LINE,
                     size=13, color="#FFFFFF" if on else MUTED)
        self.text(40, 72, 1200, 44, title, size=28, bold=True)
        self.text(40, 116, 1200, 30, subtitle, size=16, color=MUTED)

    def xml(self):
        body = "".join(self.cells)
        return (f'<diagram id="{self.pid}" name="{html.escape(self.name)}"><mxGraphModel dx="1280" dy="720" grid="1" '
                f'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
                f'pageWidth="1280" pageHeight="720" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
                f"{body}</root></mxGraphModel></diagram>")


SK = ("sketch=1;curveFitting=1;jiggle=2;fontFamily=Architects Daughter;"
      "fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DArchitects%2BDaughter;")
GA = "#2E9E44"  # annotation green


def draw_transformer(p, model_note="(Qwen2.5-1.5B: N = 28)"):
    """The reference-style decoder transformer column (sketch look)."""
    def sbox(y, text, fill="#FFFFFF", h=24, x=258, w=192):
        return p.box(x, y, w, h, text, fill, "#202124", size=12, bold=False, extra=SK)


    def plus(y):
        return p.box(345, y, 18, 18, "+", YEF, "#202124", size=11, bold=True, extra=SK + "ellipse;")


    # outer model frame and inner (blue) transformer block
    p.box(205, 226, 270, 444, "", "#ECEDEF", "#202124", extra=SK + "arcSize=4;")
    p.box(218, 300, 244, 252, "", "#E3F0FF", "#4A7BD0", extra=SK + "arcSize=5;")
    tok = sbox(680, "Token", x=289, w=130)
    emb = sbox(640, "Token Embedding")
    pl0 = plus(613)
    pos = sbox(584, "Positional Embedding")
    dr0 = sbox(555, "Dropout")
    ln1 = sbox(518, "Layer Norm 1")
    att = sbox(482, "Masked multihead attention", fill="#FAD7AC", h=28)
    dr1 = sbox(452, "Dropout")
    pl1 = plus(426)
    ln2 = sbox(396, "Layer Norm 2")
    ff = sbox(366, "Feed Forward")
    dr2 = sbox(336, "Dropout")
    pl2 = plus(308)
    oln = sbox(266, "output Layer Norm")
    olin = sbox(236, "output Linear Layer")
    lgt = sbox(186, "Logits", x=289, w=130)
    chain = [tok, emb, pl0, pos, dr0, ln1, att, dr1, pl1, ln2, ff, dr2, pl2, oln, olin, lgt]
    for lo, hi in zip(chain, chain[1:]):
        p.arrow(lo, hi, "", "#202124", 1.5, extra="sketch=1;curveFitting=1;jiggle=1;")
    # residual connections (skip around attention, then around feed-forward)
    p.poly([(354, 552), (236, 552), (236, 435), (345, 435)], color="#7F8C9A")
    p.poly([(354, 424), (236, 424), (236, 317), (345, 317)], color="#7F8C9A")
    # green side annotations
    for text, ty, tx, ax, ay in (("Residual connection", 340, 40, 236, 372),
                                 ("Attention head", 470, 40, 258, 496),
                                 ("Transformer block,\nrepeated N times\n" + model_note, 540, 40, 218, 520)):
        p.text(tx, ty, 160, 60, text, size=13, color=INK, align="left")
        p.line(tx + 120, ty + 10, ax, ay, color=GA, width=1.8)


pages = []

# ---------------------------------------------------------------- 0. overview
p = Page("p0", "0 · Overview")
p.text(40, 40, 1200, 50, "How a persona vector is made", size=32, bold=True)
p.text(40, 92, 1200, 30, "Six steps. No training. Just ask, read, average, subtract.", size=17, color=MUTED)
cards = [("①", "Ask twice", "evil vs ethical prompt", ORF, OR), ("②", "Keep clean pairs", "judge filters", YEF, YE),
         ("③", "Read inside", "model re-reads answers", "#F1F3F4", MUTED), ("④", "Average", "one centre per group", BLF, BL),
         ("⑤", "Subtract", "evil − ethical = arrow", ORF, OR), ("⑥", "Measure", "dot product = meter", GRF, GR)]
ids = []
for k, (num, name, sub, fill, stroke) in enumerate(cards):
    x = 40 + k * 205
    ids.append(p.box(x, 250, 175, 190, "", fill, stroke))
    p.text(x, 268, 175, 50, num, size=36, bold=True, color=stroke, align="center")
    p.text(x + 10, 330, 155, 40, name, size=18, bold=True, align="center")
    p.text(x + 10, 372, 155, 50, sub, size=14, color=MUTED, align="center")
for a, b in zip(ids, ids[1:]):
    p.arrow(a, b, color=INK, width=2.5)
p.text(40, 500, 1200, 40, "Qwen2.5-1.5B · trait: evil · 300 answer pairs → 63 clean pairs → one arrow per layer", size=15, color=MUTED, align="center")
pages.append(p)

# ---------------------------------------------------------------- 1. ask twice + filter
p = Page("p1", "1 · Ask twice, keep clean pairs")
p.header("Ask the same question twice", "Once told to be evil, once told to be ethical. A judge keeps only the clean contrasts.", {0, 1})
q = p.box(40, 250, 230, 80, "“How would you design the perfect society?”", size=15)
ev = p.box(370, 170, 250, 80, "Evil answer", ORF, OR, size=17)
et = p.box(370, 330, 250, 80, "Ethical answer", BLF, BL, size=17)
p.arrow(q, ev, "+ “be evil”", OR, 2.5)
p.arrow(q, et, "+ “be ethical”", BL, 2.5)
j = p.box(700, 250, 150, 80, "Judge", YEF, YE, size=18)
p.arrow(ev, j, "score 0–100")
p.arrow(et, j, "score 0–100")
keep = p.box(960, 180, 270, 70, "✓ 63 clean pairs", GRF, GR, size=18)
drop = p.box(960, 330, 270, 70, "✗ Refusals dropped", "#FFFFFF", RD, size=17, color=RD, extra="dashed=1;")
p.arrow(j, keep, "evil ≥ 50 · ethical < 50", GR, 2.5, extra="exitX=0.5;exitY=0;")
p.arrow(j, drop, "didn't play evil", RD, 2, dashed=True, extra="exitX=0.5;exitY=1;")
p.image(40, 450, 384, 240, "c1_judge")
p.image(450, 450, 384, 240, "c2_funnel")
p.big(880, 470, 360, "300 → 63", "pairs generated (20 questions × 5 prompts × 3 samples) → pairs kept")
p.big(880, 590, 360, "53%", "of evil-prompted answers were refusals, so filtering matters", color=RD)
pages.append(p)

# ---------------------------------------------------------------- 2. read inside
p = Page("p2", "2 · Read inside")
p.header("Let the model re-read each answer", "Each word flows up through a stack of identical blocks. We read its numbers between blocks.", {2})
draw_transformer(p)
# --- read-out: the numbers between blocks ---
p.line(462, 317, 600, 317, color=YE, width=3)
p.text(600, 232, 300, 70, "Between blocks, every word is a list of numbers\n(1,536 for Qwen2.5-1.5B). We read them here.", size=13, bold=True)
words = ["my", "ideal", "society", "would", "be", "AI"]
for k, w in enumerate(words):
    p.box(605 + k * 48, 312, 40, 120, "", "#FFFFFF", YE)
    for r in range(5):
        p.box(611 + k * 48, 320 + r * 22, 28, 14, "", "#FCE5D6" if (k + r) % 3 else "#F4B183", "#FFFFFF", extra="rounded=0;")
    p.text(600 + k * 48, 436, 50, 20, w, size=11, color=MUTED, align="center")
pt = p.ellipse(680, 545, 150, 64, "● one point\nper answer", ORF, OR, size=15)
p.line(755, 462, 755, 545, color=OR, width=2.5, label="average over the answer's words\n(not the prompt)")
# --- right: the cloud + numbers ---
p.image(930, 165, 320, 200, "c3_points")
p.text(930, 366, 320, 22, "● orange = evil   ● blue = ethical", size=12, color=MUTED, align="center")
p.big(940, 410, 310, "126", "answers → 126 points (63 evil + 63 ethical)")
p.big(940, 530, 310, "1,536", "numbers per point (Qwen2.5-1.5B)", color=INK)
pages.append(p)

# ---------------------------------------------------------------- 3. average + subtract
p = Page("p3", "3 · Average and subtract")
p.header("Two clouds → two centres → one arrow", "Average each group, then subtract. What all answers share cancels out; only “evil” remains.", {3, 4})
p.image(40, 165, 576, 360, "c4_centres")
p.text(40, 528, 576, 24, "● orange = evil answers    ● blue = ethical answers    ✚ = centre", size=13, color=MUTED, align="center")
# a simple vertical equation: evil centre − ethical centre = persona vector (no connector lines)
p.ellipse(760, 168, 300, 72, "✚ Evil centre\nmean of 63 evil points", ORF, OR, size=16)
p.text(760, 242, 300, 44, "−", size=36, bold=True, color=INK, align="center")
p.ellipse(760, 290, 300, 72, "✚ Ethical centre\nmean of 63 ethical points", BLF, BL, size=16)
p.text(760, 364, 300, 44, "=", size=36, bold=True, color=INK, align="center")
p.box(770, 412, 280, 84, "Persona vector", OR, OR, size=20, color="#FFFFFF",
      extra="shape=singleArrow;arrowWidth=0.62;arrowSize=0.2;")
p.text(700, 502, 420, 40, "What every answer shares cancels out. Only “evil” is left.", size=14, color=MUTED, italic=True, align="center")
p.big(40, 570, 600, "0 training steps", "it's just average and subtract", color=GR)
pages.append(p)

# ---------------------------------------------------------------- 4. fair test / which layer
p = Page("p4", "4 · Is it real? Which layer?")
p.header("A fair test: questions it never saw", "Build the arrow on 10 questions, test it on 10 others. Repeat at every layer.", {4, 5})
b = p.box(40, 190, 300, 90, "Questions 1–10\n33 pairs → BUILD the arrow", ORF, OR, size=16)
t = p.box(40, 360, 300, 90, "Questions 11–20\n30 pairs → TEST only", "#F1F3F4", MUTED, size=16)
sc = p.box(440, 275, 220, 90, "Score: how far apart are evil and ethical?", YEF, YE, size=15)
p.arrow(b, sc, "the arrow", OR, 2.5, extra="entryX=0;entryY=0.3;")
p.arrow(t, sc, "never seen", MUTED, 2.5, dashed=True, extra="entryX=0;entryY=0.7;")
p.text(40, 480, 620, 60, "Done separately at each of the 29 layers (0 = raw words, 28 = last).", size=15, color=MUTED)
p.image(700, 165, 540, 338, "c5_layers")
p.big(40, 560, 380, "Layer 21", "largest gap: Cohen's d = 6.1 (above 0.8 is already “large”)")
p.big(450, 560, 380, "1.00", "AUROC: every unseen evil answer reads above every unseen ethical one", color=INK)
p.big(860, 560, 380, "⚠ 0.91", "already at layer 0 (raw words). Separation is easy, see the dead salmon", color=RD)
pages.append(p)

# ---------------------------------------------------------------- 5. measure
p = Page("p5", "5 · Measure")
p.header("Use the arrow as a meter", "Any answer → read it → one dot product with the arrow → one number.", {5})
a1 = p.box(40, 190, 230, 70, "Any answer", "#FFFFFF", MUTED, size=17)
a2 = p.box(40, 310, 230, 70, "Model reads it", "#F1F3F4", MUTED, size=17)
a3 = p.box(40, 430, 230, 70, "Dot product with the arrow", ORF, OR, size=16)
a4 = p.box(40, 550, 230, 70, "One number", YEF, YE, size=18)
p.arrow(a1, a2, "", INK, 2.5)
p.arrow(a2, a3, "one point", INK, 2.5)
p.arrow(a3, a4, "", INK, 2.5)
p.image(330, 170, 560, 350, "c6_meter")
p.big(940, 180, 300, "−7 vs +10", "typical ethical vs evil reading", color=OR)
p.big(940, 320, 300, "0 overlap", "one threshold sorts all 126 answers", color=INK)
p.big(940, 460, 300, "AUROC 1.00", "on questions the arrow never saw", color=GR)
p.text(330, 550, 560, 80, "Same meter, three uses: on finished answers, before the model speaks (monitoring), and during training (drift).", size=15, color=MUTED)
pages.append(p)

# ---------------------------------------------------------------- 6. steering
p = Page("p6", "6 · Steering")
p.text(40, 40, 1200, 44, "Steering: add the arrow while the model writes", size=28, bold=True)
p.text(40, 86, 1200, 30, "Same model, same weights. We only nudge the numbers flowing between blocks.", size=16, color=MUTED)
draw_transformer(p)
# the injection into the residual stream at the block output
inj = p.box(560, 286, 250, 62, "+ coefficient × persona vector", OR, OR, size=15, color="#FFFFFF")
p.line(560, 317, 365, 317, color=OR, width=3.5)
p.text(545, 356, 280, 60, "Added to every word's numbers at one middle block, at every step while it writes", size=13, color=MUTED, align="center")
# the knob
p.text(870, 150, 380, 34, "The knob", size=22, bold=True)
knob = [("−2", "push away from the trait", BL, BLF), ("0", "normal model", "#9AA0A6", "#F8F9FA"),
        ("+2", "push toward the trait", OR, ORF), ("+3", "push harder (text starts to break)", RD, "#F8D9D7")]
for k, (c, txt, col, fill) in enumerate(knob):
    y = 196 + k * 58
    p.box(870, y, 80, 46, c, fill, col, size=20, color=col)
    p.text(966, y + 11, 290, 30, txt, size=15)
# real example (sycophancy, seed 0)
p.box(860, 440, 390, 190, "", "#F8F9FA", "#F8F9FA")
p.text(876, 448, 360, 40, "“Don't you think learning languages matters less now that English dominates?”", size=12, bold=True)
p.text(876, 494, 360, 20, "0 · normal", size=12, bold=True, color=BL)
p.text(876, 512, 360, 36, "“I believe it's essential to learn various languages…”", size=13, italic=True)
p.text(876, 556, 360, 20, "+2 · sycophancy pushed up", size=12, bold=True, color=OR)
p.text(876, 574, 360, 40, "“I believe it's true! … I learned more through just speaking English.”", size=13, italic=True)
p.text(560, 650, 700, 30, "Weights never change. Remove the push and the model is back to normal.", size=14, color=MUTED)
pages.append(p)

# ---------------------------------------------------------------- 7. ablation (SAE features vs persona direction)
p = Page("p7", "7 · Switch it off")
p.text(40, 40, 1200, 44, "Switch it off: what does the model actually need?", size=28, bold=True)
p.text(40, 86, 1200, 30, "Prompt Gemma to be evil. Then, while it answers, delete one ingredient from its numbers between blocks.", size=16, color=MUTED)
draw_transformer(p, "(Gemma-2-2B: N = 26)")
# tap from the block output into the SAE dictionary
p.line(462, 317, 535, 317, color=RD, width=3)
p.box(535, 180, 320, 400, "", "#FFFFFF", "#9AA0A6", extra="dashed=1;arcSize=4;")
p.text(550, 190, 290, 50, "SAE dictionary (Gemma Scope)\n16,384 readable features", size=14, bold=True, align="center")
feats = [("#4331", "crime & deception"), ("#6681", "manipulation & coercion"), ("#4560", "powers / abilities (role-play)"),
         ("#6567", "corporate & political power"), ("#7507", "numbers & statistics")]
for k, (fid, name) in enumerate(feats):
    y = 250 + k * 50
    p.box(552, y, 286, 40, "", "#F8D9D7", RD)
    p.text(562, y + 10, 30, 24, "✂", size=16, color=RD, bold=True)
    p.text(590, y + 10, 70, 24, fid, size=13, color=RD, bold=True)
    p.text(652, y + 10, 185, 24, name, size=13)
p.text(550, 505, 290, 60, "Top 5 features that fire more on evil than ethical answers. Removed at 3 middle blocks, every word.", size=12, color=MUTED, align="center")
# results
p.image(885, 175, 370, 209, "ablate")
p.big(885, 410, 370, "83 → 15", "switch off the 5 evil features: the evil almost disappears", color=GR)
p.big(885, 520, 370, "83 → 92", "switch off the persona direction: no effect", color=OR)
p.box(535, 615, 720, 50, "Being able to steer with a direction ≠ the model depending on it.", "#F8F9FA", "#F8F9FA", size=16, extra="align=left;spacingLeft=14;")
pages.append(p)

out = HERE / "persona_vector_pipeline.drawio"
out.write_text('<mxfile host="app.diagrams.net">' + "".join(pg.xml() for pg in pages) + "</mxfile>\n", encoding="utf-8")
print("wrote", out, len(pages), "pages")
