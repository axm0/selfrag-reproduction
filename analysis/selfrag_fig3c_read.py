#!/usr/bin/env python3
"""Read the plotted values of Figure 3c of Asai et al. (arXiv:2310.11511v1) from the vector drawing in the PDF.

    pdftocairo -svg -f 9 -l 9 selfrag_arxiv.pdf p9.svg        # page 9 of the arXiv PDF, poppler
    python -I analysis/selfrag_fig3c_read.py p9.svg [out.json]

The figure is not a bitmap: the PDF page holds the plotted lines and the axis ticks as drawing commands. This
script reads, for each of the two panels (PubHealth above, PopQA below), the four vertices of the red line
(retrieval frequency, right axis) and of the blue line (normalised accuracy, left axis), the tick marks of the
bottom axis and of both vertical axes, and converts vertex positions to data values by linear interpolation
between ticks. The tick VALUES are not in the drawing as numbers this script can read reliably; they are the
labels printed in the figure, typed in below (LABELS), and the script checks that the ticks are evenly spaced
and that the vertices sit on the thresholds 0, 0.1, 0.5 and 0.7.

The SVG is data downloaded from arXiv: it is parsed as text with regular expressions and nothing in it is run.
Reading uncertainty: the coordinates carry six decimals, so the conversion is exact to well below 0.001; the
uncertainty that remains is in the tick labels (see "accuracy_scale" in the output for the PubHealth left axis,
whose four ticks are printed as 1.00, 0.99, 0.99, 0.98).
"""
import json, re, sys

RED, BLUE = "rgb(83.920288%", "rgb(12.156677%"
# tick labels as printed in the figure, from the bottom tick upwards
LABELS = {
    "x": [0.0, 0.2, 0.4, 0.6],
    "PubHealth": {"frequency": [0.0, 0.5, 1.0],
                  # four evenly spaced ticks printed as 0.98, 0.99, 0.99, 1.00 (two decimals). Two readings
                  # reproduce those labels: 0.985, 0.990, 0.995, 1.000 (matplotlib's usual step; 0.985 and 0.995
                  # print as 0.98 and 0.99 because the nearest binary fractions lie just below them) and
                  # 0.98, 0.9867, 0.9933, 1.00. Both are reported.
                  "accuracy": {"step_0.005": [0.985, 0.990, 0.995, 1.000], "step_0.00667": [0.98, 0.98 + 0.02 / 3, 0.98 + 0.04 / 3, 1.0]}},
    "PopQA": {"frequency": [0.25, 0.50, 0.75, 1.00], "accuracy": {"as_printed": [0.6, 0.8, 1.0]}},
}


def paths(svg):
    """(colour, [(x, y), ...]) of every straight-line path that carries the figure's transform."""
    out = []
    for m in re.finditer(r'<path([^>]*?)d="([^"]*)"\s*transform="matrix\(0\.38246, 0, 0, -0\.38246, 374\.416, 212\.409\)"', svg):
        attrs, d = m.groups()
        if "C" in d:
            continue
        col = re.search(r'stroke="(rgb\([^,]*)', attrs)
        pts = [(float(a), float(b)) for a, b in re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", d)]
        out.append((col.group(1) if col else "", pts))
    return out


def interp(v, ticks, labels):
    assert len(ticks) == len(labels), (ticks, labels)
    steps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert max(steps) - min(steps) < 0.03, ("ticks not evenly spaced", ticks)
    return labels[0] + (v - ticks[0]) / (ticks[-1] - ticks[0]) * (labels[-1] - labels[0])


def main():
    svg = open(sys.argv[1], encoding="utf-8").read()
    P = paths(svg)
    lines = [(c, p) for c, p in P if len(p) == 4]
    ticks = [p for c, p in P if len(p) == 2 and c.startswith("rgb(0%") and abs(abs(p[0][0] - p[1][0]) + abs(p[0][1] - p[1][1]) - 3.503226) < 1e-3]
    assert len(lines) == 4, len(lines)
    out = {"source": "arXiv:2310.11511v1, page 9, Figure 3c; vector paths as converted by pdftocairo -svg",
           "thresholds": [0.0, 0.1, 0.5, 0.7], "panels": {}}
    for name, (ylo, yhi) in (("PubHealth", (200.0, 316.0)), ("PopQA", (45.0, 161.0))):
        red = [p for c, p in lines if c == RED and ylo <= p[0][1] <= yhi]
        blue = [p for c, p in lines if c == BLUE and ylo <= p[0][1] <= yhi]
        assert len(red) == 1 and len(blue) == 1
        red, blue = red[0], blue[0]
        tk = [p for p in ticks if ylo - 5 <= min(p[0][1], p[1][1]) and max(p[0][1], p[1][1]) <= yhi]
        xt = sorted({p[0][0] for p in tk if p[0][0] == p[1][0]})
        left = sorted({p[0][1] for p in tk if p[0][1] == p[1][1] and max(p[0][0], p[1][0]) < 100})
        right = sorted({p[0][1] for p in tk if p[0][1] == p[1][1] and min(p[0][0], p[1][0]) > 200})
        thr = [interp(x, xt, LABELS["x"]) for x, _ in red]
        assert all(abs(a - b) < 2e-4 for a, b in zip(thr, out["thresholds"])), thr
        assert [x for x, _ in red] == [x for x, _ in blue]
        panel = {"x_ticks": xt, "left_ticks": left, "right_ticks": right,
                 "frequency_vertices_y": [y for _, y in red], "accuracy_vertices_y": [y for _, y in blue],
                 "frequency": [round(interp(y, right, LABELS[name]["frequency"]), 4) for _, y in red],
                 "normalised_accuracy": {k: [round(interp(y, left, lab), 4) for _, y in blue]
                                         for k, lab in LABELS[name]["accuracy"].items()}}
        out["panels"][name] = panel
    out["reading_error"] = "below 0.001 in frequency (coordinates to six decimals, linear axes, evenly spaced ticks)"
    out["accuracy_scale"] = ("PubHealth left axis: four ticks printed 0.98, 0.99, 0.99, 1.00; the two tick-value readings that "
                             "print that way are both given. PopQA left axis: ticks 0.6, 0.8, 1.0 as printed.")
    js = json.dumps(out, indent=1)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8").write(js + "\n")
    print(js)


if __name__ == "__main__":
    main()
