"""Render docs/architecture.png, the pipeline diagram embedded in the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 13.2, 7.6
fig, ax = plt.subplots(figsize=(W, H), dpi=170)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.patch.set_facecolor("#ffffff")

INK, MUTED, ACCENT, FILL, EDGE = "#111418", "#5b6572", "#1f7a4d", "#f3f6f8", "#c6d0d8"

def box(x, y, w, h, title, body, edge=EDGE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                linewidth=1.3, edgecolor=edge, facecolor=FILL, zorder=2))
    ax.text(x + w/2, y + h - 0.18, title, ha="center", va="top", fontsize=11.2,
            color=INK, fontweight="bold", zorder=3)
    ax.text(x + w/2, y + h - 0.50, body, ha="center", va="top", fontsize=8.2,
            color=MUTED, linespacing=1.5, zorder=3)

def arrow(x1, y1, x2, y2, label=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.4, color=ACCENT, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.14, label, ha="center", va="bottom",
                fontsize=7.8, color=ACCENT, style="italic")

ax.text(0.22, H - 0.30, "Airithm - how a frame becomes an answer", fontsize=15.5,
        fontweight="bold", color=INK)
ax.text(0.22, H - 0.64, "each box names the module that owns that step",
        fontsize=9.0, color=MUTED)

row1, row2, bh, bw = 4.35, 2.05, 1.66, 2.24
xs = [0.22, 2.96, 5.70, 8.44, 11.18]

box(xs[0], row1, bw, bh, "Camera or video", "webcam frame or mp4 file\ntracking.VideoSource")
box(xs[1], row1, bw, bh, "Hand tracking", "MediaPipe HandLandmarker\n21 landmarks, index tip\ntracking.HandTracker")
box(xs[2], row1, bw, bh, "Pen up / down", "extended index or pinch,\nhysteresis so it cannot\nchatter  tracking.py")
box(xs[3], row1, bw, bh, "Ink canvas", "strokes survive frames,\nundo stack, raster layer\ncanvas.InkCanvas")
box(xs[4], row1, bw, bh, "Symbol split", "pen-up groups strokes,\nx-overlap merges them,\n'=' tested on geometry\nsegments.py")

box(xs[0], row2, bw, bh, "Display", "ink, per-symbol label and\nconfidence, expression,\nanswer  render.compose")
box(xs[1], row2, bw, bh, "Evaluate", "parsed to a tree then\nwalked - never eval()\nexpr.solve")
box(xs[2], row2, bw, bh, "Expression", "labels to tokens; adjacent\ndigits merge into a number\nexpr.tokens_from_labels")
box(xs[3], row2, bw, bh, "Classifier", "MLP over pixels + HOG,\n13 classes: 0-9, +, -, x\nmodel.GlyphModel")
box(xs[4], row2, bw, bh, "Normalise", "crop to ink, longest side\n20 px, centre of mass in\n28x28  glyph.group_to_patch")

for i in range(4):
    arrow(xs[i] + bw, row1 + bh/2, xs[i+1], row1 + bh/2)
arrow(xs[4] + bw/2, row1, xs[4] + bw/2, row2 + bh)
for i in range(4, 0, -1):
    arrow(xs[i], row2 + bh/2, xs[i-1] + bw, row2 + bh/2)
arrow(xs[0] + bw/2, row2 + bh, xs[0] + bw/2, row1)

ax.text(0.22, 1.34, "Why '=' is geometric", fontsize=10.4, fontweight="bold", color=INK)
ax.text(0.22, 1.06,
        "Two stacked horizontal bars in the last symbol group trigger evaluation. A learned label for '=' would put the "
        "trigger behind a classifier mistake; geometry cannot be talked out of the answer.",
        fontsize=8.6, color=MUTED)
ax.text(0.22, 0.64, "Why the parser", fontsize=10.4, fontweight="bold", color=INK)
ax.text(0.22, 0.36,
        "Recognised text is never handed to eval(). Tokens go through a recursive-descent parser and the tree is walked, "
        "so a misread symbol can produce a wrong number but cannot execute anything.",
        fontsize=8.6, color=MUTED)

fig.savefig("docs/architecture.png", bbox_inches="tight", facecolor="#ffffff")
print("wrote docs/architecture.png")
