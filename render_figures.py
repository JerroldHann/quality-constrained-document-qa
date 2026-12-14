"""Build vector print masters from the fixed panels and analytical schematics."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from docqa.replay import votes, document, receipts, natural, fixed, load, MIB

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b6c8d6",
        "svg.hashsalt": "thesis",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
K, B, T, V, A, R, G, L, W = (
    "#142f43",
    "#225e97",
    "#00786c",
    "#7048a4",
    "#a55509",
    "#b23138",
    "#506678",
    "#e2eaf0",
    "white",
)


def save(name):
    for ext in ("svg", "pdf"):
        plt.savefig(
            out / (name + "." + ext),
            bbox_inches="tight",
            pad_inches=0.065,
            metadata={"Date": None} if ext == "svg" else {"CreationDate": None},
        )
    path = out / (name + ".svg")
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")
    plt.close()


def canvas(h):
    global ax
    fig, ax = plt.subplots(figsize=(7.5, h / 80))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 600), ylim=(h, 0))
    ax.axis("off")


def text(x, y, s, c=K, w=False, align="left", size=10):
    ax.text(
        x,
        y,
        s,
        va="center",
        ha=align,
        color=c,
        weight="bold" if w else "normal",
        fontsize=size,
    )


def title(y, s):
    text(1, y, s, K, True, size=11)


def rect(x, y, w, h, c, edge=W, hatch=None):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=c, edgecolor=edge, lw=0.7, hatch=hatch)
    )


def line(x, y, u, v, c=G, dash=False, lw=1):
    ax.plot([x, u], [y, v], color=c, ls="--" if dash else "-", lw=lw)


def arrow(x, y, u, v, c=G):
    ax.annotate(
        "",
        (u, v),
        (x, y),
        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.25, shrinkA=0, shrinkB=0),
    )


def mid(x, y, s, c=K, w=False):
    text(x, y, s, c, w, "center")


def band(x, y, w, s, c, h=20):
    rect(x, y, w, h, c)
    mid(x + w / 2, y + h / 2, s, W, True)


def grid(x, y, n, m, c, d=9, layers=1):
    for i in reversed(range(layers)):
        rect(x + i * 4, y - i * 4, n * d, m * d, L, c)
    for i in range(n):
        for j in range(m):
            rect(x + d * i, y + d * j, d, d, c if (i + 2 * j) % 4 else L)


def page(x, y):
    for i in [2, 1, 0]:
        rect(x + i * 5, y - i * 4, 42, 50, W, G)
    rect(x + 4, y + 5, 33, 4, B)
    for j in range(3):
        rect(x + 5 + j * 11, y + 25 - j * 5, 8, 8 + j * 5, T)
    for j in range(2):
        line(x + 5, y + 38 + j * 5, x + 35 - j * 8, y + 38 + j * 5, G)


def rule(y):
    line(0, y, 600, y, L, lw=1.6)


canvas(378)
title(10, "A    Document reuse and request-private inference")
page(8, 45)
grid(115, 53, 5, 4, T, 9, 3)
grid(229, 52, 6, 4, T, 9, 2)
grid(366, 46, 3, 5, B, 9, 4)
grid(467, 50, 6, 4, B, 9, 2)
for x, u in [(64, 105), (174, 221), (294, 354), (411, 456), (534, 593)]:
    arrow(x, 68, u, 68)
for x, s in [
    (34, "Pages"),
    (139, "RGB + grid"),
    (257, "Vision features"),
    (384, "Embeddings"),
    (499, "Transformer"),
]:
    mid(x, 110, s)
mid(567, 45, "Tokens", B)
text(5, 143, "Question", B, True)
for j in range(6):
    rect(80 + 12 * j, 137, 12, 13, B)
arrow(158, 143, 381, 143, B)
arrow(381, 143, 381, 119, B)
mid(266, 133, "Tokenize afresh", B)
text(425, 142, "Prefill → decode", B, True)
line(257, 42, 257, 31, T)
line(257, 31, 328, 31, T)
arrow(328, 31, 328, 67, T)
text(245, 31, "Hit by content + configuration", T, True, "right")
rule(164)
title(183, "B    Projected K/V at one layer")
grid(10, 211, 8, 4, B, 9, 3)
arrow(97, 229, 133, 229)
for i, (x, w, s, c) in enumerate(
    [
        (139, 102, "Raw", B),
        (241, 80, "Packed", V),
        (321, 80, "Packed", V),
        (401, 68, "Tail", A),
    ]
):
    band(x, 214, w, s, c, 29)
arrow(473, 229, 505, 229)
grid(514, 217, 7, 3, V)
mid(52, 264, "K and V")
mid(253, 264, "Sealed pages • row-local recovery", V)
mid(434, 264, "BF16", A)
mid(550, 264, "GQA read")
rule(282)
title(300, "C    Separate service evaluation")
for i, (name, a, b) in enumerate([("Lane 1", 84, 227), ("Lane 2", 122, 264)]):
    y = 319 + i * 27
    text(4, y + 10, name)
    band(a, y, b - a, "Active prefix", V)
    arrow(b, y + 10, b + 28, y + 10)
    text(b + 35, y + 10, "Release", T)
line(367, 315, 367, 372, A, True, 1.5)
text(381, 328, "Deadline", A, True)
text(381, 356, "Count timely completions")
save("overview")

canvas(212)
title(10, "A    Immutable document path")
page(9, 42)
for x, n, c, s in [
    (134, 5, B, "RGB"),
    (269, 6, T, "Image fields"),
    (423, 6, V, "Features"),
]:
    grid(x, 48, n, 4, c, 9, 3)
    mid(x + 25, 102, s, c, True)
    line(x + n * 9 + 20, 31, x + n * 9 + 20, 112, c, True)
for a, b, s in [(66, 128, "Decode"), (205, 262, "Process"), (349, 416, "Encode")]:
    arrow(a, 64, b, 64)
    mid((a + b) / 2, 46, s)

rule(123)
title(141, "B    Private language path")
text(3, 176, "Question")
arrow(66, 176, 117, 176)
grid(123, 169, 6, 1, B, 13)
arrow(208, 176, 270, 176)
band(275, 163, 178, "Language prefill", B, 25)
arrow(456, 176, 511, 176)
grid(521, 161, 7, 3, B, 10, 2)
mid(155, 202, "Fresh tokens")
mid(556, 204, "Private KV")
line(484, 64, 484, 151, T)
arrow(484, 151, 393, 162, T)
save("dependency")

canvas(216)
title(10, "A    Two questions on one document   /   schematic order")
for x, t in [(132, "First request"), (366, "Second request")]:
    text(x, 38, t, G, True)
for j, name in enumerate(["Native", "Reuse"]):
    y = 53 + 32 * j
    text(4, y + 11, name, K, True)
    for x in [132, 366]:
        if j and x == 366:
            band(x, y, 107, "Hit + transfer", T)
        else:
            band(x, y, 107, "Insert" if j else "Encode", T if j else B)
        band(x + 107, y, 103, "Prefill + run", K)
line(185, 108, 185, 118, T)
arrow(185, 118, 413, 118, T)
text(420, 119, "Resident features", T)
rule(135)
for i, (s, u) in enumerate(
    [
        ("Question changes", "Keep features and rebuild language positions and KV."),
        ("Bytes or grid change", "Reprocess the image and recompute vision features."),
        ("Weights change", "Discard dependent features even if dimensions match."),
    ]
):
    text(3, 151 + i * 26, s, A, True)
    text(171, 151 + i * 26, u)
save("reusekeys")

canvas(265)
title(10, "A    One word of 128")
for i, d in enumerate("1011111010010011"):
    band(3 + 17 * i, 41, 17, d, A if i == 0 else B if i < 9 else T, 25)
for x, s, c in [(12, "S", A), (87, "Exponent 125", B), (212, "Fraction 19", T)]:
    mid(x, 81, s, c, True)
text(3, 112, "Retain sign + fraction", T, True)
text(178, 112, "147 = 10010011")
text(3, 138, "Range  121 … 127", B, True)
text(178, 138, "Span 6 → 3 bits")
text(3, 164, "Code  125 − 121", V, True)
text(178, 164, "4 = 100")
line(291, 5, 291, 184, L)
text(306, 10, "B    Row payload in bytes", K, True, size=11)
for j, (s, b) in enumerate([("0–3", 2), ("4–7", 3), ("8–15", 4), ("≥16", 8)]):
    y = 37 + 35 * j
    text(307, y + 11, s, G, True)
    if b == 8:
        band(353, y, 204, "Raw BF16", B, 23)
    else:
        band(353, y, 102, "128", T, 23)
        band(455, y, 12.75 * b, str(16 * b), V, 23)
    text(594, y + 11, str(128 + 16 * b), K, True, "right")
text(306, 183, "Span")
text(354, 183, "Sign + fraction", T)
text(462, 183, "Offsets", V)
rule(198)
text(3, 218, "Descriptor", V, True)
for x, w, s in [(88, 108, "Offset · 32"), (196, 82, "Min · 8"), (278, 84, "Width · 8")]:
    band(x, 207, w, s, V)
text(378, 218, "Field widths in bits", G)
text(3, 249, "Restore", K, True)
text(
    88,
    249,
    "121 + 4 = 125     →     1  |  01111101  |  0010011     →     identical word",
    B,
    True,
)
save("encoding")

canvas(243)
title(10, "Single stream    /    order of operations")
for i, s in enumerate(
    ["Stage", "Size", "Reserve", "Pack", "Verify", "Publish", "Read", "Retire"]
):
    x = 135 + i * 59
    mid(x, 40, s, K, i == 5)
    line(x, 54, x, 58, G)
for j, s in enumerate(["Source BF16", "Destination", "Visible entry", "Credit held"]):
    text(1, 70 + 28 * j, s, K, True)
band(112, 59, 318, "Raw binding valid through validation", B)
band(247, 87, 183, "Speculative extent", G)
band(430, 87, 126, "Committed", V)
band(112, 115, 318, "Old mapping", B)
band(430, 115, 126, "New mapping", V)
band(247, 143, 183, "Both allocations", A)
band(430, 143, 126, "Destination", V)
line(430, 49, 430, 172, K, True, 1.5)
arrow(556, 153, 591, 153, T)
text(593, 184, "Reclaim after last use", T, True, "right")
rule(195)
text(1, 209, "Insufficient credit", A, True)
text(156, 209, "Keep a valid raw binding or withdraw and retry admission.")
text(1, 233, "Invalid payload", R, True)
text(156, 233, "Stop publication and report the failed check.")
save("lifetime")

canvas(235)
title(10, "A    Logical sequence   /   63 visible positions")
for j, (s, c) in enumerate(
    [
        ("P0   •   0–15", V),
        ("P1   •   16–31", B),
        ("P2   •   32–47", V),
        ("Tail   •   48–62", A),
    ]
):
    x = 6 + 149 * j
    mid(x + 68, 40, s, c, True)
    for i in range(16):
        rect(
            x + i * 8.5,
            56,
            8.5,
            17,
            c if j < 3 or i < 15 else W,
            c if j == 3 and i == 15 else W,
        )
    mid(
        x + 68, 94, ["C   /   16", "A   /   16", "D   /   16", "B   /   15"][j], K, True
    )
text(3, 119, "Table entries give extent ID / valid length.")
text(595, 119, "Position 63 masked", A, True, "right")
rule(135)
title(151, "B    Physical address order   /   schematic widths")
for x, w, c, s in [
    (5, 154, B, "A  Raw"),
    (159, 50, G, "Free"),
    (209, 150, A, "B  Open tail"),
    (359, 112, V, "C  Packed"),
    (471, 15, G, ""),
    (486, 107, V, "D  Packed"),
]:
    band(x, 174, w, s, c, 29)
arrow(6, 219, 593, 219)
save("consume")

canvas(225)
title(10, "Paged decode   /   two query heads share one KV head")
grid(4, 50, 7, 2, B, 12)
mid(48, 93, "Query pair", B, True)
band(4, 120, 85, "Descriptor", V)
for i in range(8):
    rect(4 + 10.5 * i, 149, 10.5, 19, T if i < 6 else V)
arrow(94, 148, 143, 148, V)
grid(150, 134, 6, 2, V, 14)
mid(177, 110, "K, V words", V, True)
arrow(230, 131, 230, 63, V)
arrow(96, 62, 245, 62, B)
for i in range(10):
    for j in range(2):
        rect(
            252 + i * 12,
            50 + j * 12,
            12,
            12,
            [B, L, G, T][(i + j) % 4] if i < 8 else W,
            G if i >= 8 else W,
        )
mid(310, 93, "Visible scores")
mid(360, 35, "Mask", G)
arrow(376, 62, 433, 62)
for j, s in enumerate(["m    maximum", "z     normalizer", "a     weighted sum"]):
    text(443, 51 + j * 23, s, K, True)
line(238, 148, 407, 148, V)
arrow(407, 148, 407, 93, V)
arrow(407, 93, 435, 93, V)
mid(323, 137, "V contribution", V)
arrow(509, 111, 509, 131)
band(442, 135, 143, "Merge   →   a / z", K, 27)
rule(182)
text(3, 203, "32 positions per chunk", B, True)
text(184, 203, "Restore inside the warp, accumulate, then discard.")
save("attention")


canvas(185)
title(10, "Preservation depends on what is compared")
for j, (a, b) in enumerate(
    [
        ("Stored word", "All 16 bits must agree."),
        ("Matched execution", "Check positions, logits and tokens."),
        ("Task quality", "Compare the lower bound with −ε."),
    ]
):
    y = 47 + 55 * j
    text(3, y, a, K, True)
    text(352, y, b)
    if j < 2:
        rule(y + 27)
for j in [0, 1]:
    for i, c in enumerate("1011111010010011"):
        rect(166 + i * 10, 35 + j * 13, 10, 12, B if c == "1" else L)
    grid(166 + j * 99, 89, 5, 2, V, 12)
mid(245, 102, "=", G, True)
line(166, 157, 325, 157)
line(193, 139, 193, 175, A, True)
line(213, 157, 297, 157, T, lw=3)
ax.plot(243, 157, "o", color=T)
mid(176, 144, "−ε", A)
save("preserve")

canvas(181)
title(10, "What stays together in a paired comparison?")
for j, (a, b) in enumerate(
    [
        ("One source", "Keep all questions in a resampled source."),
        ("One input", "Align both arithmetic histories step by step."),
        ("One trace", "Keep all arrivals, including missed deadlines."),
    ]
):
    y = 47 + 53 * j
    text(3, y, a, K, True)
    text(287, y, b)
    if j < 2:
        rule(y + 26)
for i, c in enumerate([B, V]):
    grid(122, 29 + i * 18, 5, 1, c, 15)
    grid(215, 29 + i * 18, 3, 1, c, 15)
    for t in range(6):
        rect(124 + t * 23, 84 + i * 17, 20, 13, c)
    for x, w in [(125, 28), (165, 47), (227, 32)]:
        rect(x, 137 + i * 17, w + i * 7, 13, c)
save("pairs")

canvas(183)
title(10, "Financial evidence   /   constructed example")
for i, (a, b, c) in enumerate(
    [("Block", "Period", "Revenue"), ("E1", "Earlier", "80"), ("E2", "Later", "100")]
):
    y = 45 + i * 28
    rect(3, y - 13, 218, 26, L if i != 1 else W)
    for x, s in zip([9, 72, 151], [a, b, c]):
        text(x, y, s, B if i else K, True)
arrow(230, 75, 272, 75)
text(282, 44, "Relative change", K, True)
text(282, 74, "(100 − 80) / 80", B, True)
text(282, 102, "Scale   percent", T)
arrow(406, 75, 445, 75)
text(458, 46, "Restricted AST", K, True)
text(458, 75, "0.25 → 25%", T, True)
text(458, 102, "Valid execution")
rule(125)
text(3, 144, "Semantic check", R, True)
text(139, 144, "Reversing the years also yields a valid expression.")
text(139, 169, "The executor cannot decide which year the question asks about.")
save("specialist")

canvas(172)
title(10, "One fixed page across all layers   /   bytes per row")
band(5, 40, 400, "Main payload   200", B, 33)
rect(405, 40, 18, 33, A)
band(423, 40, 112, "Escape   56", V, 33)
line(414, 74, 414, 89, A)
text(418, 97, "9   descriptor + slack", A, True, "right")
text(5, 97, "GPU   209", B, True)
mid(480, 97, "Pinned host", V, True)
rule(117)
text(5, 137, "Shared page", K, True)
text(146, 137, "Both references retain all layers and the entire escape slice.")
text(5, 160, "Last release", T, True)
text(146, 160, "Return the complete page to the pool.")
save("redesign_exact_kv_ownership")

canvas(181)
title(10, "Bounded-page engine    /    dispatch by query count")
for j, (s, c, n) in enumerate([("Below 16", B, 1), ("16 or more", V, 5)]):
    y = 59 + j * 76
    text(2, y, s, c, True)
    grid(124, y - 5 * n, 5, n, c, 10)
    arrow(184, y, 224, y)
    grid(233, y - 21, 4, 4, T, 10)
    arrow(282, y, 319, y)
    for i in range(n):
        for k in range(6):
            rect(328 + 10 * k, y - 5 * n + i * 10, 10, 10, c if k <= i + 1 else L)
    text(412, y - 10, ["Scalar arithmetic", "M32 / N32 tile"][j], c, True)
    text(412, y + 11, ["Merge guard", "Final-layer guard"][j])
mid(150, 31, "Q")
mid(253, 31, "Restored K/V")
mid(358, 31, "Scores")
save("redesign_tiled_consumer")


def axes(n=1, h=2.6, gap=0.38):
    fig, aa = plt.subplots(1, n, figsize=(7.35, h), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.98, wspace=gap)
    for p in aa[0]:
        p.set_axisbelow(True)
        p.grid(axis="x", color=L, lw=0.8)
    return aa[0]


def head(p, s):
    p.set_title(s, loc="left", weight="bold", fontsize=10.6, pad=13, color=K)


def bars(p, names, v, c, fmt=".2f", room=0.4):
    y = np.arange(len(v))
    p.barh(y, v, color=c, height=0.56)
    p.set(yticks=y, yticklabels=names, xlim=(0, max(v) * (1 + room)))
    p.invert_yaxis()
    for i, val in enumerate(v):
        p.text(
            val + max(v) * 0.025,
            i,
            format(val, fmt),
            color=c[i],
            va="center",
            weight="bold",
        )


p, q = axes(2, 2.3)
voting = votes()
head(p, "A    Seed and majority EM")
for j, (name, c) in enumerate([("TAT-DQA", B), ("TAT-QA", T)]):
    row = voting[name.lower().replace("-", "")]
    vals = row["seed_em"] + [row["majority"]]
    p.plot(range(4), vals, "o-" if not j else "s--", color=c, label=name)
p.set(
    xticks=range(4), xticklabels=["1701", "1702", "1703", "Vote"], ylim=(0.682, 0.735)
)
p.legend(loc="lower right", frameon=False, fontsize=9)
head(q, "B    Forwards per question")
bars(
    q,
    ["Full vote", "TAT-DQA", "TAT-QA"],
    [3, voting["tatdqa"]["forwards"], voting["tatqa"]["forwards"]],
    [G, B, T],
    ".3f",
)
save("specialist_ensemble")

p, q = axes(2, 2.25, 0.52)
head(p, "A    Contiguous, 160 MiB (ms)")
bars(p, ["Native", "RGB", "Encoded"], [151.15, 126.30, 83.02], [B, G, T], ".2f", 0.54)
head(q, "B    Encoded vs native (%)")
bars(q, ["96 MiB", "160 MiB"], [8.61, 5.76], [A, A])
save("processor_locality")

(p,) = axes(1, 2.45)
x = np.arange(24) / 5
p.axvspan(1.6, 2, color=A, alpha=0.12)
for v, c, t in [(1, B, "Raw"), (0.8, V, "Packed")]:
    p.step(
        x,
        np.minimum(4, np.floor(x / v + 1e-9)),
        ls="-" if v == 1 else "--",
        where="post",
        lw=2,
        color=c,
        label=t,
    )
p.set(
    yticks=range(5),
    ylabel="Admissible lanes",
    xlabel="Available storage / raw bytes per lane",
    xlim=(0, 4.6),
    ylim=(-0.1, 4.4),
)
p.legend(frameon=False, loc="upper left")
p.annotate(
    "Second lane",
    xy=(1.8, 1.6),
    xytext=(0.26, 2.32),
    color=A,
    arrowprops=dict(arrowstyle="->", color=A),
)
save("threshold")

p, q = axes(2, 2.5, 0.46)
head(p, "A    Allocation lifetimes (schematic)")
for i, (n, s, e, c) in enumerate(
    [
        ("Weights", 0, 3, B),
        ("Vision", 0, 1, T),
        ("Activations", 1, 2, A),
        ("Workspace", 1, 3, G),
        ("KV state", 1, 3, V),
        ("Reserved", 0, 3, L),
    ]
):
    p.barh(i, e - s, left=s, color=c, height=0.5)
p.set(
    yticks=range(6),
    yticklabels=[
        "Weights",
        "Vision",
        "Activations",
        "Workspace",
        "KV state",
        "Reserved",
    ],
    xticks=[0.5, 1.5, 2.5],
    xticklabels=["Vision", "Prefill", "Decode"],
    xlim=(0, 3),
)
p.invert_yaxis()
head(q, "B    Sampled board use (GiB)")
for a, data in load("board").items():
    t, v = np.array(data).T
    q.scatter(
        t,
        v / 1024,
        s=11,
        marker="o" if a == "raw" else "x",
        color=B if a == "raw" else V,
        label=a.title(),
    )
q.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.01))
q.set(xlabel="Seconds from first sample", ylim=(5, 8.6))
save("memory")

(p,) = axes(1, 2.55)
head(p, "ANLS change from the 3,072 cap (percentage points)")
p.axvline(-1, color=A, ls="--")
p.axvline(0, color=G, lw=1)
s = receipts()
names = ["CORD 1280", "CORD 1536", "SROIE 1280", "SROIE 1536"]
for i, name in enumerate(names):
    v = s[name]
    m = v["mean"] * 100
    lo, hi = np.array(v["ci95"]) * 100
    p.errorbar(
        m,
        i,
        xerr=[[m - lo], [hi - m]],
        fmt="o" if i < 2 else "D",
        capsize=4,
        color=B if i < 2 else T,
        lw=2,
    )
p.set(yticks=range(4), yticklabels=names, ylim=(3.6, -0.6), xlim=(-1.5, 0.75))
p.text(-1.46, 0.1, "Margin", color=A, weight="bold")
p.axhline(1.5, color=L)
save("receipt")

slides, pdf, model = map(document, ["slides", "pdf", "model"])
p, q = axes(2, 2.45, 0.55)
head(p, "A    Mean request time (s)")
head(q, "B    KV + workspace (MiB)")
bars(
    p,
    ["HF", "HF + reuse", "Raw + reuse", "Packed + reuse"],
    [slides[a]["wall_s"] for a in ["hf", "reuse", "raw_reuse", "packed"]],
    [K, T, B, V],
    ".3f",
    0.47,
)
bars(
    q,
    ["Raw", "Packed"],
    [slides[a]["backing"] / MIB for a in ["raw_reuse", "packed"]],
    [B, V],
    ".1f",
    0.47,
)
save("slide")
p, q = axes(2, 3, 0.3)
head(p, "A    Mean latency (s)")
head(q, "B    Board peak (GiB)")
c = [K, B, T, B, V, B, V]
names = [
    "Native HF",
    "HF expanded",
    "HF + reuse¹",
    "Grouped Raw²",
    "Grouped Packed²",
    "Expanded Raw",
    "Expanded Packed",
]
arms = list(pdf)[:7]
bars(p, names, [pdf[a]["wall_s"] for a in arms], c, ".3f", 0.46)
bars(q, [""] * 7, [pdf[a]["nvml_peak"] / 2**30 for a in arms], c)
save("attribution")

p, q = axes(2, 2.5, 0.25)
head(p, "A    Endpoint saving (%)")
head(q, "B    Board saving (%)")
for axx, key, u in [(p, "backing", 20.53), (q, "nvml_peak", 0.55)]:

    def saving(d, a="raw"):
        return 100 * (1 - d["packed"][key] / d[a][key])

    vals = [saving(slides, "raw_reuse"), u, saving(pdf), saving(model)]
    if axx == p:
        bars(
            p,
            ["Slides · 2B", "PDF 36 · 2B", "PDF 54 · 2B", "PDF 54 · 4B"],
            vals,
            [V] * 4,
        )
    else:
        q.barh(range(4), vals, color=[V, V, V, A], height=0.56)
        q.set(ylim=p.get_ylim(), xlim=(-1.45, 1.25), yticks=[])
        q.axvline(0, color=K, lw=0.8)
        for i, v in enumerate(vals):
            q.text(
                v + (0.06 if v > 0 else -0.06),
                i,
                f"{v:.2f}",
                ha="left" if v > 0 else "right",
                va="center",
                color=V if v > 0 else A,
                weight="bold",
            )
save("ledger")
(p,) = axes(1, 1.7)
start = 0
for name, v, c in [
    ("Preparation", 4.53, A),
    ("Other work to first token", 13.52, B),
    ("After first token", 37.80, V),
]:
    p.barh(0, v, left=start, color=c, height=0.5, label=name)
    p.text(
        start + v / 2, 0, f"{v:.2f}", ha="center", va="center", color=W, weight="bold"
    )
    start += v
p.set(
    yticks=[],
    ylim=(-0.5, 0.5),
    xlim=(0, 56),
    xlabel="Additional mean time per request (ms)",
)
p.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.34), frameon=False)
save("cost")

s = fixed()
p, q = axes(2, 2.95, 0.48)
head(p, "A    Deadline goodput (requests/s)")
head(q, "B    Packed vs Raw (%, paired 95% CI)")
for a, (dx, dy) in zip([768, 928, 944, 960], [(4, 9), (-53, 0), (-18, -17), (-27, 10)]):
    v = s[a]
    c = V if a == 768 else B
    p.scatter(v["slab"], v["rate"], s=51, marker="D" if a == 768 else "o", color=c)
    p.annotate(
        ("Packed " if a == 768 else "Raw ") + str(a),
        (v["slab"], v["rate"]),
        xytext=(dx, dy),
        textcoords="offset points",
        color=c,
        weight="bold",
        size=9,
    )
p.set(xlim=(744, 995), ylim=(1.558, 1.632), xlabel="Actual physical slab (MiB)")
q.axvspan(-5, 0, color=V, alpha=0.06)
q.axvline(-5, color=A, ls="--")
q.axvline(0, color=G, lw=1)
for i, a in enumerate([928, 944, 960]):
    v = s[a]
    m = v["delta"] * 100
    lo, hi = np.array(v["ci95"]) * 100
    q.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D", capsize=4, color=V, lw=2)
    q.text(m, i - 0.19, f"{m:.2f}%", ha="center", color=V, weight="bold")
q.set(
    yticks=range(3),
    yticklabels=["Raw 928", "Raw 944", "Raw 960"],
    xlim=(-5.5, 0.3),
    ylim=(2.45, -0.6),
    xlabel="Relative change in mean rate",
)
q.text(-4.8, 2.32, "−5% tolerance", color=A)
save("service")

s = natural()
fig, aa = plt.subplots(1, 3, figsize=(7.6, 2.4), sharey=True)
fig.subplots_adjust(wspace=0.28)
for axx, k, h, limits in zip(
    aa,
    ["lanes", "rate", "correct"],
    ["A    Peak lanes", "B    On time / s", "C    Correct & timely / s"],
    [(0.78, 2.7), (1, 1.13), (0.36, 0.44)],
):
    head(axx, h)
    for j, cap in enumerate([384, 640, 960]):
        a, b = [s[cap][arm][k] for arm in ["raw", "packed"]]
        axx.plot([a, b], [j, j], color=G, lw=1.4)
        axx.plot(a, j, "o", color=B, label="Raw" if j == 0 else None, ms=8)
        axx.plot(
            b, j, "D", mfc=W, mec=V, mew=1.5, label="Packed" if j == 0 else None, ms=5
        )
    axx.set(
        yticks=range(3),
        yticklabels=["374.08", "630.08", "950.08"],
        ylim=(2.5, -0.5),
        xlim=limits,
    )
    axx.grid(axis="x", color=L)
aa[0].set_ylabel("Actual slab (MiB)")
aa[1].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
save("lanes")
