"""Write stats/cumulative.svg and stats/anomalies.md from data/.

  python3 tools/stats.py

build.py runs this after rebuilding data/. Both outputs are generated: never edit them by hand.
"""
import glob
import json
import math
import os

import numpy as np

import m4p

DATA = os.path.join(m4p.REPO, "data")
STATS = os.path.join(m4p.REPO, "stats")
TOP = 100
TOP_EXTRA = 25

W, H = 900, 500
LEFT, RIGHT, TOP_PAD, BOTTOM = 78, 40, 64, 48
INSET_P = 10000
INSET_W, INSET_H = 380, 210
MINUS = "−"
STYLE = """
.bg{fill:#ffffff}.ink{fill:#191919}.ink2{fill:#666666}.grid{stroke:#e6e6e6}.axis{stroke:#999999}
.frame{fill:#ffffff;stroke:#999999}
.zero{stroke:#999999;stroke-dasharray:4 3}.line{stroke:#257de0;fill:none}.band{fill:#257de0;fill-opacity:.2}
text{font-family:system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif}
@media (prefers-color-scheme:dark){.bg{fill:#191919}.ink{fill:#efefef}.ink2{fill:#9c9c9c}.grid{stroke:#2e2e2e}
.frame{fill:#191919;stroke:#666666}.axis,.zero{stroke:#666666}.line{stroke:#338ced}.band{fill:#338ced}}
"""


def load():
    """Every data/ entry, keyed by int p, in order of p."""
    entries = {}
    for path in sorted(glob.glob(os.path.join(DATA, "*.json"))):
        with open(path) as fh:
            entries.update((int(p), e) for p, e in json.load(fh).items())
    return dict(sorted(entries.items()))


def num(x, digits=0):
    """x with thousands separators and a true minus sign."""
    return f"{x:,.{digits}f}".replace("-", MINUS)


def nice_step(span, target=6):
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)


def panel(ps, y, sd, x0, y0, w, h, x_max, ticks, font):
    """SVG for y ± sd against p on linear axes [0, x_max] in the plot box (x0, y0, w, h)."""
    y_step = nice_step(float(np.max(y + sd) - np.min(y - sd)), ticks)
    y_lo = math.floor(np.min(y - sd) / y_step) * y_step
    y_hi = math.ceil(np.max(y + sd) / y_step) * y_step

    def sx(p):
        return x0 + p / x_max * w

    def sy(v):
        return y0 + (y_hi - v) / (y_hi - y_lo) * h

    # Per pixel column, the band's extremes and the line's lowest and highest points, so no fluctuation is lost.
    col = np.minimum((ps / x_max * w).astype(int), int(w) - 1)
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    ends = np.r_[starts[1:], len(ps)]
    cx = [sx(ps[a:b].mean()) for a, b in zip(starts, ends)]
    hi_band, lo_band = np.maximum.reduceat(y + sd, starts), np.minimum.reduceat(y - sd, starts)
    upper = " ".join(f"{x:.1f},{sy(v):.1f}" for x, v in zip(cx, hi_band))
    lower = " ".join(f"{x:.1f},{sy(v):.1f}" for x, v in zip(cx[::-1], lo_band[::-1]))
    idx = sorted({i for a, b in zip(starts, ends) for i in (a + np.argmin(y[a:b]), a + np.argmax(y[a:b]))})
    line = " ".join(f"{sx(ps[i]):.1f},{sy(y[i]):.1f}" for i in idx)

    out = []
    v = y_lo
    while v <= y_hi + y_step / 2:
        out.append(f'<line class="grid" x1="{x0}" x2="{x0 + w}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>')
        out.append(f'<text class="ink2" x="{x0 - 6}" y="{sy(v) + font / 3:.1f}" font-size="{font}" '
                   f'text-anchor="end">{num(v)}</text>')
        v += y_step
    x_step = nice_step(x_max, 5)
    for k in range(int(x_max // x_step) + 1):
        x = sx(k * x_step)
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + h}"/>')
        out.append(f'<text class="ink2" x="{x:.1f}" y="{y0 + h + font + 5}" font-size="{font}" '
                   f'text-anchor="middle">{num(k * x_step)}</text>')
    if y_lo < 0 < y_hi:
        out.append(f'<line class="zero" x1="{x0}" x2="{x0 + w}" y1="{sy(0):.1f}" y2="{sy(0):.1f}"/>')
    out.append(f'<line class="axis" x1="{x0}" x2="{x0 + w}" y1="{y0 + h}" y2="{y0 + h}"/>')
    out.append(f'<polygon class="band" points="{upper} {lower}"/>')
    out.append(f'<polyline class="line" stroke-width="{1.5 if font < 11 else 2}" stroke-linejoin="round" '
               f'points="{line}"/>')
    return out, sx, sy


def cumulative_svg(entries):
    """p + the sum of log4.mean over the primes below p, with a band of one sd of that sum.

    The main panel spans every exponent; an inset in its empty upper right shows p < INSET_P on its own y scale.
    """
    ps = np.array(list(entries), float)
    # Sums over the primes strictly below p.
    y = ps + np.r_[0.0, np.cumsum([e["log4"]["mean"] for e in entries.values()])[:-1]]
    sd = np.sqrt(np.r_[0.0, np.cumsum([e["log4"]["sd"] ** 2 for e in entries.values()])[:-1]])
    pw, ph = W - LEFT - RIGHT, H - TOP_PAD - BOTTOM
    x_max = nice_step(ps[-1], 5) * math.ceil(ps[-1] / nice_step(ps[-1], 5))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'role="img" aria-labelledby="t">',
           f"<style>{STYLE}</style>",
           f'<rect class="bg" width="{W}" height="{H}"/>',
           f'<text id="t" class="ink" x="{LEFT}" y="24" font-size="16" font-weight="600">'
           f"p + Σ log4(1 {MINUS} φ(N)/N) over the primes q &lt; p</text>",
           f'<text class="ink2" x="{LEFT}" y="44" font-size="12">model mean, shaded ±1 sd '
           f"(√ of summed variances); N = (2^(4p) {MINUS} 1)/15</text>"]
    body, sx, sy = panel(ps, y, sd, LEFT, TOP_PAD, pw, ph, x_max, 6, 11)
    out += body
    out.append(f'<text class="ink2" x="{LEFT + pw / 2:.0f}" y="{H - 10}" font-size="12" '
               f'text-anchor="middle">p</text>')
    last = len(ps) - 1
    out.append(f'<text class="ink" x="{LEFT + 12}" y="{TOP_PAD + ph - 14}" font-size="12">'
               f'at p = {num(ps[last])}: {num(y[last])} ± {num(sd[last])}</text>')

    ix, iy = W - RIGHT - INSET_W - 8, TOP_PAD + 8
    small = ps < INSET_P
    out.append(f'<rect class="frame" x="{ix}" y="{iy}" width="{INSET_W}" height="{INSET_H}" rx="4"/>')
    out.append(f'<text class="ink" x="{ix + 10}" y="{iy + 17}" font-size="11" font-weight="600">'
               f"p &lt; {num(INSET_P)}</text>")
    body, _, _ = panel(ps[small], y[small], sd[small], ix + 54, iy + 26, INSET_W - 74, INSET_H - 50, INSET_P, 4, 10)
    out += body
    out.append("</svg>")
    return "\n".join(out) + "\n"


def smallest(e):
    """The smallest listed factor of the entry and its part, or None."""
    found = [(int(q), part) for part, qs in e.get("factors", {}).items() for q in qs]
    return min(found) if found else None


def log_2p(x, p):
    return math.log(x) / math.log(2 * p)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def anomalies_md(entries):
    sure, open_ = [], []
    for p, e in entries.items():
        s = smallest(e)
        if s and e.get("q0_smallest", 1.0) >= m4p.SURE:
            sure.append((log_2p(s[0], p), p, s, f"{e['q0_smallest']:.6f}" if "q0_smallest" in e else "TF"))
        else:
            open_.append((e["sure_bits"] / math.log2(2 * p), p, s))
    sure.sort(key=lambda r: (-r[0], r[1]))
    open_.sort(key=lambda r: (-r[0], r[1]))
    uncertain = sorted(entries.items(), key=lambda pe: (-pe[1]["log4"]["sd"], pe[0]))[:TOP_EXTRA]
    crowded = sorted(entries.items(), key=lambda pe: (-sum(map(len, pe[1].get("factors", {}).values())), pe[0]))
    crowded = crowded[:TOP_EXTRA]

    out = ["# Anomalies", "",
           "Generated by `tools/stats.py` from `data/`: never edit by hand. Factors and parts are as in `data/`; "
           "every factor q of N is 2kp + 1.", "",
           f"## Largest known smallest factors ({TOP})", "",
           "Exponents whose smallest prime factor q0 (other than 3 and 5) is known, ranked by "
           "log_2p(q0) = ln q0 / ln 2p. `sure` is TF where q0 lies below the TF depth 2^tf, so is proven "
           f"smallest; otherwise it is `q0_smallest`, the model's chance that ECM, P-1 and each part's TF missed "
           f"no smaller factor, and the list takes those at {m4p.SURE} or above.", "",
           table(["p", "log_2p(q0)", "bits", "part", "q0", "k", "sure"],
                 [(p, f"{v:.3f}", f"{math.log2(q):.1f}", part, q, (q - 1) // (2 * p), how)
                  for v, p, (q, part), how in sure[:TOP]]), "",
           f"## Smallest factor still unknown ({TOP})", "",
           f"Of the {len(open_):,} exponents whose smallest factor is neither below 2^tf nor sure to {m4p.SURE}, the "
           f"{TOP} whose smallest factor is surely largest relative to p. `sure_bits` is the size 2^b below which "
           f"the model is {m4p.SURE} sure N has no unknown factor, from TF, ECM and P-1 together; the list is "
           "ranked by log_2p(2^b). Where a factor is known it bounds the smallest from above, and `sure` is the "
           "chance it is the smallest.", "",
           table(["p", "log_2p(2^b) above", "sure_bits", "tf", "smallest known", "log_2p", "part", "sure"],
                 [(p, f"{v:.3f}", entries[p]["sure_bits"], entries[p]["tf"],
                   *((s[0], f"{log_2p(s[0], p):.3f}", s[1], f"{entries[p]['q0_smallest']:.6f}") if s else ("",) * 4))
                  for v, p, s in open_[:TOP]]), "",
           f"## Least certain log4 ({TOP_EXTRA})", "",
           "The model's largest sd of log4(1 - phi(N)/N).", "",
           table(["p", "sd", "mean", "known", "tf"],
                 [(p, e["log4"]["sd"], e["log4"]["mean"], e["log4"].get("known", ""), e["tf"])
                  for p, e in uncertain]), "",
           f"## Most listed factors ({TOP_EXTRA})", "",
           "Listed factors only: those at or above 2^(ceil(log2(p q0)) + 20) are left out of `data/`.", "",
           table(["p", "factors", "M", "W", "L", "A"],
                 [(p, sum(map(len, e.get("factors", {}).values())),
                   *(len(e.get("factors", {}).get(part, [])) for part in ("M", "W", "L", "A")))
                  for p, e in crowded]), ""]
    return "\n".join(out)


def write(path, text):
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)
    print(os.path.relpath(path, m4p.REPO))


def main():
    entries = load()
    os.makedirs(STATS, exist_ok=True)
    write(os.path.join(STATS, "cumulative.svg"), cumulative_svg(entries))
    write(os.path.join(STATS, "anomalies.md"), anomalies_md(entries))


if __name__ == "__main__":
    main()
