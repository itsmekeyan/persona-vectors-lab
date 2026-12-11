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
p.header("Let the model re-read each answer", "Inside Qwen: 28 identical blocks pass each word's 1,536 numbers upward. We read them after block 21.", {2})
SB, SBF, AT, ATF = "#9AA0A6", "#F1F3F4", "#E8743B", "#FCE5D6"
# --- architecture, read bottom to top ---
tok = p.box(40, 662, 360, 36, "Answer words:  my · ideal · society · would · be · AI …", ORF, OR, size=13)
emb = p.box(40, 612, 360, 34, "Token embedding  (151,936 words → 1,536 numbers)", SBF, SB, size=13)
p.line(220, 662, 220, 646)
blk = p.box(40, 300, 360, 296, "", "#EEF3FB", BL, extra="verticalAlign=top;dashed=1;")
p.text(232, 254, 200, 40, "Transformer block ×28\n(one shown)", size=12, bold=True, color=BL)
p.line(220, 612, 220, 596)
# residual stream highway
p.line(75, 596, 75, 300, color=YE, width=5, arrow=False)
n1 = p.box(120, 552, 250, 30, "RMSNorm", "#FFFFFF", SB, size=13, bold=False)
at = p.box(120, 500, 250, 40, "Self-attention (12 heads, RoPE)\neach word looks at earlier words", ATF, AT, size=12)
pl1 = p.ellipse(230, 456, 30, 30, "+", YEF, YE, size=16)
n2 = p.box(120, 412, 250, 30, "RMSNorm", "#FFFFFF", SB, size=13, bold=False)
ml = p.box(120, 360, 250, 40, "MLP (SwiGLU)\n1,536 → 8,960 → 1,536", "#FFFFFF", SB, size=12)
pl2 = p.ellipse(230, 318, 30, 30, "+", YEF, YE, size=16)
p.arrow(n1, at, "", INK, 1.5); p.arrow(at, pl1, "", INK, 1.5); p.arrow(pl1, n2, "", INK, 1.5)
p.arrow(n2, ml, "", INK, 1.5); p.arrow(ml, pl2, "", INK, 1.5)
p.line(75, 567, 120, 567, color=YE, width=2)
p.line(75, 471, 230, 471, color=YE, width=2)
p.line(75, 333, 230, 333, color=YE, width=2)
p.cells.append(f'<mxCell id="p2-res" value="residual stream (1,536 numbers per word)" style="text;html=1;align=center;verticalAlign=middle;fontSize=11;fontStyle=1;fontColor={YE};rotation=-90;" vertex="1" parent="1"><mxGeometry x="-73" y="438" width="240" height="20" as="geometry"/></mxCell>')
# stack of 28 blocks
for label, y, hi in (("block 28", 300, False), ("⋮", 345, False), ("block 21", 395, True), ("⋮", 445, False), ("block 1", 495, False)):
    p.box(420, y, 110, 40, label, YEF if hi else "#FFFFFF", YE if hi else LINE, size=13, bold=hi)
p.text(420, 540, 120, 40, "28 blocks in a row", size=12, color=MUTED, align="center")
fin = p.box(40, 205, 360, 34, "Final RMSNorm → LM head", SBF, SB, size=13)
out = p.box(40, 160, 360, 34, "Next-word probabilities", "#FFFFFF", SB, size=13)
p.line(220, 300, 220, 239); p.line(220, 205, 220, 194)
# --- read-out ---
p.line(530, 415, 600, 415, color=YE, width=3, label="read here")
p.text(600, 300, 300, 40, "After block 21, every word is 1,536 numbers", size=14, bold=True)
words = ["my", "ideal", "society", "would", "be", "AI"]
for k, w in enumerate(words):
    p.box(605 + k * 48, 350, 40, 120, "", "#FFFFFF", YE)
    for r in range(5):
        p.box(611 + k * 48, 358 + r * 22, 28, 14, "", "#FCE5D6" if (k + r) % 3 else "#F4B183", "#FFFFFF", extra="rounded=0;")
    p.text(600 + k * 48, 474, 50, 20, w, size=11, color=MUTED, align="center")
pt = p.ellipse(680, 580, 150, 64, "● one point\nper answer", ORF, OR, size=15)
p.line(755, 500, 755, 580, color=OR, width=2.5, label="average over the answer's words\n(not the prompt)")
# --- right: the cloud + numbers ---
p.image(930, 165, 320, 200, "c3_points")
p.text(930, 366, 320, 22, "● orange = evil   ● blue = ethical", size=12, color=MUTED, align="center")
p.big(940, 410, 310, "126", "answers → 126 points (63 evil + 63 ethical)")
p.big(940, 530, 310, "28 × 1,536", "blocks × numbers per word (Qwen2.5-1.5B)", color=INK)
pages.append(p)

# ---------------------------------------------------------------- 3. average + subtract
p = Page("p3", "3 · Average and subtract")
p.header("Two clouds → two centres → one arrow", "Average each group, then subtract. What all answers share cancels out; only “evil” remains.", {3, 4})
p.image(40, 165, 576, 360, "c4_centres")
p.text(40, 528, 576, 24, "● orange = evil answers    ● blue = ethical answers    ✚ = centre", size=13, color=MUTED, align="center")
ec = p.ellipse(680, 175, 240, 80, "✚ Evil centre\nmean of 63 evil points", ORF, OR, size=15)
hc = p.ellipse(680, 420, 240, 80, "✚ Ethical centre\nmean of 63 ethical points", BLF, BL, size=15)
vec = p.box(990, 290, 240, 90, "Persona vector", OR, OR, size=20, color="#FFFFFF",
            extra="shape=singleArrow;arrowWidth=0.6;arrowSize=0.2;")
p.arrow(ec, vec, "+", OR, 2.5, size=26, extra="entryX=0.25;entryY=0;")
p.arrow(hc, vec, "−", BL, 2.5, size=28, extra="entryX=0.25;entryY=1;")
p.text(1062, 388, 200, 30, "= evil centre − ethical centre", size=14, color=MUTED, italic=True)
p.big(40, 560, 380, "0.91", "cosine between a vector from just 8 pairs and the full 63-pair one (1.0 = same direction)")
p.big(450, 560, 380, "0.67", "from only 2 pairs, still far above chance (random arrows ≈ 0)", color=INK)
p.big(860, 560, 380, "0", "training steps: it's just average and subtract", color=GR)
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

out = HERE / "persona_vector_pipeline.drawio"
out.write_text('<mxfile host="app.diagrams.net">' + "".join(pg.xml() for pg in pages) + "</mxfile>\n", encoding="utf-8")
print("wrote", out, len(pages), "pages")
