"""Figures and numbers of the paper, from the CSV files in results-v2.

Usage: python experiments/make_figures.py IMAGE_DIR PAPER_DIR
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import steganography as hdt  # noqa: E402

RES = os.path.join(ROOT, "results-v2")
# colour, marker, line style
STYLE = {
    "variable": ("#0B5FA5", "o", "-", "HDT-PVD (proposed)"),
    "hill": ("#2B2B2B", "s", "-", "HILL"),
    "v1": ("#B5651D", "D", "--", "HDT-PVD, first version"),
    "pvd": ("#8A5FA8", "^", "--", "Wu–Tsai PVD"),
    "lsbm": ("#7A7A7A", "v", ":", "LSB matching"),
    "lsbr": ("#A0A0A0", "P", ":", "LSB replacement"),
}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "axes.titlelocation": "left"})


def rows(*path):
    with open(os.path.join(RES, *path), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overview():
    fig = plt.figure(figsize=(7.1, 2.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(1, 36))
    ax.axis("off")

    def box(x, y, w, h, text, face="#F2F4F7", edge="#5B6770"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                    fc=face, ec=edge, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                     color="#2B2B2B", shrinkA=0, shrinkB=0))
    ax.add_patch(Rectangle((23.5, 7.5), 53, 23, fc="#E6EFF8", ec="none"))
    ax.text(50, 33, "Plan: computed by sender and receiver", ha="center",
            va="center", fontsize=8, color="#0B4377")
    box(0.3, 21.5, 16, 8, "Key and nonce")
    box(0.3, 9, 16, 8, "Cover image\nor stego image")
    box(25, 21, 14, 8, "Tiles, pivots,\nrange shifts")
    box(25, 9, 14, 8, "Range\nof each pixel")
    box(43, 9, 14, 8, "Range image\nand cost")
    box(61, 9, 14, 8, "Pixels in\nsecret order")
    box(83.7, 21, 16, 8, "Sender: embed\nwithin ranges")
    box(83.7, 9, 16, 8, "Receiver: read\nand check tag")
    arrow((16.3, 25.5), (25, 25.5))
    arrow((16.3, 13), (25, 13))
    arrow((32, 21), (32, 17))
    arrow((39, 13), (43, 13))
    arrow((57, 13), (61, 13))
    arrow((75, 14.5), (83.7, 24))
    arrow((75, 13), (83.7, 13))
    arrow((39, 26), (66, 17))
    arrow((92, 21), (92, 17))
    ax.text(93, 19, "stego", ha="left", va="center", fontsize=7)
    ax.text(50, 4, "Pivots and ranges do not change during embedding, so both sides obtain the same plan",
            ha="center", va="center", fontsize=7.5)
    return fig


def tiles(image):
    img = np.array(Image.open(image))
    master = hdt.master_key("figure", "2")
    outs = []
    for p in (0.1, 0.4):
        data = np.random.default_rng(0).bytes(int(p * img.size / 8))
        st, info = hdt.embed_array(img, data, master)
        outs.append(st != img)
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.0))
    n, r0, c0 = 64, 190, 235
    axs[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axs[0].add_patch(Rectangle((c0, r0), n, n, fc="none", ec="#E8A200", lw=1.4))
    axs[1].imshow(img, cmap="gray", vmin=0, vmax=255)
    for r, c, h, w, p, _ in info["tiles"]:
        if r0 - 8 < r < r0 + n and c0 - 8 < c < c0 + n:
            axs[1].add_patch(Rectangle((c - .5, r - .5), w, h, fc="none", ec="#E8A200", lw=0.5))
            axs[1].plot(c + p % w, r + p // w, ".", color="#4FC3F7", ms=3)
    axs[1].set(xlim=(c0 - .5, c0 + n - .5), ylim=(r0 + n - .5, r0 - .5))
    for a, d in zip(axs[2:], outs):
        a.imshow(~d, cmap="gray", vmin=0, vmax=1, interpolation="none")
    for a, t in zip(axs, ("(a) Cover", "(b) Tiles and pivots", "(c) Changed, 0.1 bpp", "(d) Changed, 0.4 bpp")):
        a.set_title(t, fontsize=8)
        a.set(xticks=[], yticks=[])
        for s in a.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.6)
    fig.subplots_adjust(wspace=0.06, left=0.01, right=0.99, bottom=0.01, top=0.88)
    return fig


def error_table(name="main_detection.csv"):
    """{(method, payload, features): P_E of each split}"""
    t = {}
    for r in rows("detection", name):
        t.setdefault((r["method"], float(r["payload_bpp"]), r["features"]), {})[int(r["split"])] = float(r["p_e"])
    return {k: np.array([v[i] for i in sorted(v)]) for k, v in t.items()}


def detection(t):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True)
    pay = (0.1, 0.2, 0.4)
    names = (("spam", "SPAM"), ("srm", "SRM subset"), ("grid", "Grid attack"))
    for a, (f, title) in zip(axs, names):
        a.axhline(0.5, color="#9A9A9A", lw=0.8, ls=(0, (2, 2)))
        for j, (m, (col, mk, ls, lab)) in enumerate(STYLE.items()):
            y = np.array([t[m, p, f].mean() for p in pay])
            e = np.array([t[m, p, f].std(ddof=1) for p in pay])
            a.errorbar(np.array(pay) + (j - 2.5) * 0.004, y, e, color=col, marker=mk, ls=ls, label=lab,
                       ms=4.5 if m == "variable" else 3.5, lw=1.8 if m == "variable" else 1.1,
                       elinewidth=0.8, zorder=5 if m == "variable" else 3)
        a.set(title=title, xticks=pay, xlim=(0.07, 0.43), ylim=(-0.015, 0.53))
        a.set_yticks([0, .1, .2, .3, .4, .5])
    axs[0].set_ylabel("Detection error $P_E$")
    axs[1].set_xlabel("Payload (bits per pixel)")
    axs[2].text(0.425, 0.507, "guessing", ha="right", va="bottom", fontsize=7, color="#5A5A5A")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.52, -0.13), columnspacing=2)
    fig.subplots_adjust(wspace=0.07, left=0.08, right=0.99, top=0.9, bottom=0.17)
    return fig


def classical():
    r = rows("classical", "classical.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw={"width_ratios": [1, 1.15]})
    order = ("cover", "lsbr", "lsbm", "pvd", "v1", "variable", "hill")
    label = ("Cover", "LSB repl.", "LSB match.", "Wu–Tsai", "First ver.", "Proposed", "HILL")
    a = axs[0]
    for i, m in enumerate(order):
        v = np.array([float(x["rs_estimate"]) for x in r if x["method"] == m
                      and (m == "cover" or x["payload_bpp"] == "0.4")])
        lo, q1, q2, q3, hi = np.percentile(v, (5, 25, 50, 75, 95))
        c = STYLE[m][0] if m in STYLE else "#2E7D5B"
        a.plot([lo, hi], [i, i], color=c, lw=1)
        a.plot([q1, q3], [i, i], color=c, lw=5, solid_capstyle="butt", alpha=0.55)
        a.plot(q2, i, "o", color=c, ms=4.5, mec="white", mew=0.6)
    a.axvline(0, color="#9A9A9A", lw=0.7, zorder=0)
    a.set(yticks=range(len(order)), yticklabels=label, xlabel="RS estimate (bpp)", ylim=(6.6, -0.6))
    a.set_title("(a)", fontweight="bold")
    b = axs[1]
    with open(os.path.join(RES, "classical", "mean_pdh.csv")) as f:
        pd = {(x[0], x[1]): np.array(x[2:], float) for x in list(csv.reader(f))[1:]}
    d = np.arange(-40, 41)
    for m in ("lsbm", "v1", "pvd", "hill", "variable"):
        col, mk, ls, lab = STYLE[m]
        b.plot(d, 1000 * (pd[m, "0.4"] - pd["cover", "0"]), color=col, ls=ls, lw=1.8 if m == "variable" else 1.1,
               label=lab, marker=mk, ms=3, markevery=(2 if m != "variable" else 0, 6))
    b.axhline(0, color="#9A9A9A", lw=0.7, zorder=0)
    b.set(xlim=(-26, 26), xlabel="Horizontal pixel difference", ylabel="Change in share (per 1000 pairs)")
    b.set_title("(b)", fontweight="bold")
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.13), columnspacing=1.6)
    fig.subplots_adjust(wspace=0.32, left=0.11, right=0.99, top=0.9, bottom=0.17)
    return fig


def main():
    images, paper = sys.argv[1:3]
    style()
    out = os.path.join(paper, "figures")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(HERE, "image_list.csv"), encoding="utf-8") as f:
        camel = list(csv.DictReader(f))[3]["ImageID"]
    for name, fig in (("fig1_overview", overview()),
                      ("fig2_tiles", tiles(os.path.join(images, camel + ".png"))),
                      ("fig3_detection", detection(error_table())),
                      ("fig4_classical", classical())):
        fig.savefig(os.path.join(out, name + ".pdf"), dpi=400)
        plt.close(fig)


if __name__ == "__main__":
    main()
