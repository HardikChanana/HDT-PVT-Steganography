"""LaTeX tables and numbers of the paper, from the CSV files in results-v2.

Usage: python experiments/make_tables.py PAPER_DIR
"""
import math
import os
import sys

import numpy as np
from scipy.stats import t as student

from make_figures import error_table, rows

PAY = (0.1, 0.2, 0.4)
FEATURES = (("spam", "SPAM"), ("srm", "SRM subset"), ("grid", "Grid attack"))
MAIN = (("lsbr", "LSB replacement"), ("lsbm", "LSB matching"), ("pvd", "Wu--Tsai PVD"),
        ("v1", "HDT-PVD, first version"), ("variable", r"\textbf{HDT-PVD (proposed)}"), ("hill", "HILL (simulated)"))
VARIANTS = (("fixed_keyed", "Fixed tiles, keyed pivots"), ("fixed_public", "Fixed tiles, centre pivots"),
            ("variable_noshift", "No range shift"), ("variable_nogate", "No texture selection"))


def difference(a, b):
    """Mean of b - a over paired splits and its 95 % interval, corrected for
    overlapping training sets (Nadeau and Bengio 2003; test/train ratio 1)."""
    d = b - a
    n = len(d)
    half = student.ppf(0.975, n - 1) * d.std(ddof=1) * math.sqrt(1 / n + 1)
    return d.mean(), half


def psnr(mse):
    return 10 * math.log10(255 ** 2 / mse)


def write(folder, name, lines):
    with open(os.path.join(folder, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def detection_tables(out, prefix, suffix):
    t = error_table(prefix + "_detection.csv")
    head = r"Method & " + " & ".join(r"\multicolumn{3}{c}{%s}" % n for _, n in FEATURES) + r" \\"
    pay = " & " + " & ".join(["0.1 & 0.2 & 0.4"] * 3) + r" \\ \midrule"
    rule = r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}"
    lines = [r"\begin{tabular}{l*{9}{c}}", r"\toprule", head, rule, pay]
    for m, lab in MAIN:
        lines.append(lab + " & " + " & ".join(
            "%.3f" % t[m, p, f].mean() for f, _ in FEATURES for p in PAY) + r" \\")
    write(out, "table_detection" + suffix, lines + [r"\bottomrule", r"\end{tabular}"])
    print(prefix, "largest SD over splits", max(v.std(ddof=1) for v in t.values()))

    lines = [r"\begin{tabular}{l*{9}{c}}", r"\toprule", head.replace("Method", "Variant"), rule, pay]
    lines.append("Proposed: $P_E$ & " + " & ".join(
        "%.3f" % t["variable", p, f].mean() for f, _ in FEATURES for p in PAY) + r" \\ \midrule")
    for m, lab in VARIANTS:
        a, b = [], []
        for f, _ in FEATURES:
            for p in PAY:
                d, h = difference(t["variable", p, f], t[m, p, f])
                a.append((r"$\mathbf{%+.3f}$" if abs(d) > h else "$%+.3f$") % d)
                b.append(r"{\scriptsize$\pm$%.3f}" % h)
                print(m, f, p, "%.4f +- %.4f" % (d, h))
        lines += [lab + " & " + " & ".join(a) + r" \\", " & " + " & ".join(b) + r" \\"]
    write(out, "table_ablation" + suffix, lines + [r"\bottomrule", r"\end{tabular}"])


def main():
    out = sys.argv[1]
    detection_tables(out, "main", "")
    detection_tables(out, "boss", "_boss")
    q = {}
    for r in rows("detection", "main_distortion.csv"):
        q.setdefault((r["method"], float(r["payload_bpp"])), []).append(
            (float(r["mse"]), float(r["change_rate"]), float(r["max_change"])))
    lines = [r"\begin{tabular}{l*{6}{c}r}", r"\toprule",
             r" & \multicolumn{3}{c}{PSNR (dB)} & \multicolumn{3}{c}{Changed pixels (\%)} & Largest \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Method & 0.1 & 0.2 & 0.4 & 0.1 & 0.2 & 0.4 & change \\ \midrule"]
    for m, lab in MAIN:
        a = {p: np.array(q[m, p]) for p in PAY}
        ps = [np.nanmean(10 * np.log10(255 ** 2 / a[p][:, 0])) for p in PAY]
        lines.append(lab + " & " + " & ".join("%.1f" % v for v in ps) + " & "
                     + " & ".join("%.1f" % (100 * np.nanmean(a[p][:, 1])) for p in PAY)
                     + " & %d" % np.nanmax([np.nanmax(a[p][:, 2]) for p in PAY]) + r" \\")
        print(m, "images without room", [int(np.isnan(a[p][:, 0]).sum()) for p in PAY])
    write(out, "table_quality", lines + [r"\bottomrule", r"\end{tabular}"])

    lines = [r"\begin{tabular}{lrrccc}", r"\toprule",
             r" & & & \multicolumn{3}{c}{PSNR (dB)} \\ \cmidrule(lr){4-6}",
             r"Image & Bytes & bpp & Wu--Tsai PVD & First version & Proposed \\ \midrule"]
    last = None
    for r in rows("benchmark", "benchmark_sipi.csv"):
        name = r["image"].capitalize() + (" (colour)" if r["colour"] == "1" else "")
        if last and name != last:
            lines.append(r"\addlinespace")
        lines.append(" & ".join([name if name != last else "", r["payload_bytes"], "%.3f" % float(r["payload_bpp"])]
                                + ["%.2f" % float(r["psnr_db_" + m]) if r["psnr_db_" + m] else "--"
                                   for m in ("pvd", "v1", "variable")]) + r" \\")
        last = name
    write(out, "table_benchmark", lines + [r"\bottomrule", r"\end{tabular}"])

    c = {}
    for r in rows("classical", "classical.csv"):
        c.setdefault((r["method"], r["payload_bpp"]), []).append(
            (float(r["rs_estimate"]), float(r["chi_square_p"]), float(r["pdh_l1"])))
    for k, v in c.items():
        v = np.array(v)
        print(k, len(v), "RS median %.4f IQR %.4f %.4f" % tuple(np.percentile(v[:, 0], (50, 25, 75))),
              "chi p>0.5: %.4f" % (v[:, 1] > .5).mean(), "p<0.05 %.4f" % (v[:, 1] < .05).mean(),
              "PDH L1 mean %.4f" % v[:, 2].mean())
    e = rows("classical", "extraction.csv")
    cap = np.array([float(r["capacity_bpp"]) for r in e])
    print("capacity mean %.3f min %.3f max %.3f" % (cap.mean(), cap.min(), cap.max()),
          "full ok", sum(int(r["full_capacity_ok"]) for r in e), "3500 ok", sum(int(r["ok_3500B"]) for r in e),
          "wrong accepted", sum(int(r["wrong_keys_accepted_of_5"]) for r in e), "of", 5 * len(e),
          "embed s %.3f extract s %.3f" % (np.median([float(r["embed_s"]) for r in e]), np.median([float(r["extract_s"]) for r in e])))


if __name__ == "__main__":
    main()
