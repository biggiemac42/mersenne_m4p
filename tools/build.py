"""Rebuild data/, data_pretty/ (a human-readable line per exponent) and stats/ (via stats.py) from the sheet imports
in import/ and the machine logs in logs/.

The output depends only on those inputs, so any machine can rebuild and a conflict in data/ is resolved by
pulling and rebuilding. Every factor is checked to be a prime factor of N before it is written.
Usage: python3 tools/build.py
"""
import csv
import json
import math
import multiprocessing
import os
import sys
import time

import sympy

import m4p
import stats
import steps

IMPORT = os.path.join(m4p.REPO, "import")
DATA = os.path.join(m4p.REPO, "data")
# One line per exponent: p, the size below which the model is m4p.SURE sure N has no unknown factor (from TF, ECM and
# P-1 together, rounded down to one figure), then the factors data/ lists, ascending.
PRETTY = os.path.join(m4p.REPO, "data_pretty")
PRETTY_HEADER = "exponent, no unknown factor below (99.9% sure), known factors ascending"
SD_FLOOR = 1e-14
# Exponents per task of the parallel build.
CHUNK = 500
_EX, _EXTERNAL = {}, {}


def csv_rows(name):
    with open(os.path.join(IMPORT, name), newline="") as fh:
        return [[c.strip() for c in r] for r in list(csv.reader(fh))[1:] if r and r[0].strip()]


def load_imports():
    """{p: {"factors": set, "tf": int}} from the Google Sheets exports."""
    ex = {}

    def entry(p):
        return ex.setdefault(p, {"factors": set(), "tf": None})

    # Smallest known factor (lo == hi), or the TF depth 2^b as lo when no factor is below it.
    for r in csv_rows("old_tf_bounds.csv"):
        p, lo = int(r[0]), int(r[1])
        e = entry(p)
        if r[2] and int(r[2]) == lo:
            e["factors"].add(lo)
            # The levels below q0 found nothing; q0's own level may have stopped at the find.
            e["tf"] = lo.bit_length() - 1
        else:
            if lo & (lo - 1):
                raise SystemExit(f"old_tf_bounds.csv p={p}: open lower bound {lo} is not a power of 2")
            e["tf"] = lo.bit_length() - 1
            if r[2]:
                e["factors"].add(int(r[2]))
    # Every factor below 2^depth is known (p <= 51203).
    for r in csv_rows("bitdepths.csv"):
        entry(int(r[0]))["tf"] = int(r[1])
    for r in csv_rows("more_factors.csv"):
        entry(int(r[0]))["factors"].update(int(c) for c in r[3:] if c)
    # Tab-separated: p, then per-part t-levels or factor sizes, then factors.
    with open(os.path.join(IMPORT, "oversized_m4p_upto100k.tsv")) as fh:
        for line in fh:
            cells = [c.strip() for c in line.rstrip("\r\n").split("\t")]
            if cells[0].isdigit():
                entry(int(cells[0]))["factors"].update(int(c) for c in cells[5:] if c)
    return ex


def apply_events(ex):
    """Add log events: factors, completed TF ranges, and ECM work and P-1 runs per part."""
    ranges = {}
    for ev in m4p.read_events():
        p = ev["p"]
        e = ex.setdefault(p, {"factors": set(), "tf": None})
        kind = ev["ev"]
        if kind == "tf":
            ranges.setdefault(p, []).append((ev["lo"], ev["hi"]))
            e["factors"].update(int(q) for q in ev["factors"])
        elif kind == "factor":
            e["factors"].add(int(ev["q"]))
        elif kind == "ecm":
            w = m4p.curve_work(ev["b1"], ev["b2"], ev["curves"])
            curves = e.setdefault("curves", {})
            for part in m4p.NUMBERS[ev["number"]]:
                curves[part] = curves.get(part, 0.0) + w
        elif kind == "ecm_work":
            totals = e.setdefault("totals", {})
            totals[ev["part"]] = totals.get(ev["part"], 0.0) + ev["work"]
        elif kind == "pm1":
            pm1 = e.setdefault("pm1", {})
            for part in m4p.NUMBERS[ev["number"]]:
                pm1.setdefault(part, []).append((ev["b1"], ev["b2"]))
        else:
            raise SystemExit(f"unknown event kind {kind!r}: {ev}")
    for p, rs in ranges.items():
        tf = m4p.tf_depth(p, ex[p]["tf"])
        for lo, hi in sorted(rs):
            if lo <= tf:
                tf = max(tf, hi)
        ex[p]["tf"] = tf


def listed_factors(p, factors):
    """The factors below the cutoff, ascending: the ones data/ lists and the model uses."""
    factors = sorted(factors)
    if not factors:
        return []
    limit = 2 ** m4p.cutoff_bits(p, factors[0])
    return [q for q in factors if q < limit]


def load_external():
    """Others' effort by part: {"ecm": {part: [(p_max, t if the part has a known factor, t if not)]},
    "tf": {part: [(p_max, bits)]}}."""
    external = {"ecm": {}, "tf": {}}
    for r in csv_rows("gimps_ecm.csv"):
        external["ecm"].setdefault(r[0], []).append((int(r[1]), float(r[2]), float(r[3])))
    for r in csv_rows("external_tf.csv"):
        external["tf"].setdefault(r[0], []).append((int(r[1]), int(r[2])))
    return external


def model_inputs(p, e, external):
    """(part of every factor, the listed factors, ECM work per part, TF depth per part, P-1 runs per part) for p.

    A part's ECM work is the larger of GIMPS's depth and the recorded ecm_work totals (both count everyone's
    effort), plus the curves logged as ecm events. A part's TF depth is the larger of this database's and others'."""
    part_of_q = {q: m4p.check_factor(p, q) for q in e["factors"]}
    factored = set(part_of_q.values())
    depth = m4p.tf_depth(p, e["tf"])
    work, tf = {}, {}
    for part in m4p.PARTS:
        floor = max((m4p.work_for_t(t_fac if part in factored else t_none)
                     for p_max, t_fac, t_none in external["ecm"].get(part, []) if p <= p_max), default=0.0)
        w = max(floor, e.get("totals", {}).get(part, 0.0)) + e.get("curves", {}).get(part, 0.0)
        if w > 0:
            work[part] = w
        tf[part] = max([depth] + [bits for p_max, bits in external["tf"].get(part, []) if p <= p_max])
    return part_of_q, listed_factors(p, e["factors"]), work, tf, e.get("pm1", {})


def entry_json(p, e, external):
    return entry(p, e, external)[0]


def entry(p, e, external):
    """(the data/ entry, the data_pretty/ line) of p."""
    part_of_q, factors, work, tf, pm1 = model_inputs(p, e, external)
    by_part = {}
    for q in factors:
        by_part.setdefault(part_of_q[q], []).append(q)
    known, mean, sd = m4p.model(p, factors, tf, work, pm1)
    out = {"tf": m4p.tf_depth(p, e["tf"])}
    t = {part: round(m4p.t_for_work(work[part]), 1) for part in m4p.PARTS if work.get(part, 0) > 0}
    if t:
        out["t"] = t
    if pm1:
        out["pm1"] = {part: list(max(pm1[part], key=lambda r: (r[1], r[0]))) for part in m4p.PARTS if pm1.get(part)}
    if factors:
        out["factors"] = {part: [str(q) for q in by_part[part]] for part in m4p.PARTS if by_part.get(part)}
    # Below 2^tf the smallest listed factor is proven smallest; above, or with none listed, the model says how
    # likely it is the smallest, and below what size it is sure no unknown factor hides.
    q0 = min(factors) if factors else None
    prob, sure_bits = m4p.smallest_unknown(p, q0, tf, work, pm1)
    if q0 is None or q0 >= 2 ** out["tf"]:
        if prob is not None:
            out["q0_smallest"] = round(prob, 6)
        out["sure_bits"] = math.floor(sure_bits * 10) / 10
    pretty = ", ".join([str(p), sci1(sure_bits)] + [str(q) for q in factors])
    log4 = {"known": round(known, 7)} if known is not None else {}
    # Below SD_FLOOR the spread is float rounding, not the model.
    log4.update(mean=round(mean, 7), sd=float(f"{sd:.2g}") if sd >= SD_FLOOR else 0.0)
    out["log4"] = log4
    if sd >= SD_FLOOR:
        nxt = steps.next_steps(p, factors, work, tf, out["tf"], pm1, sd)
        if nxt:
            out["next"] = {"best": max(nxt, key=lambda kind: nxt[kind][0]),
                           **{kind: [sig2(step[0]), sig2(step[1])] + step[2:] for kind, step in nxt.items()}}
    return out, pretty


def sig2(x):
    return float(f"{x:.2g}")


def sci1(bits):
    """2^bits rounded down to one significant figure, as 3e18."""
    x = bits * math.log10(2)
    exp = math.floor(x)
    # The relative nudge keeps exact powers like 2^3 = 8 from landing a hair under their leading digit.
    digit = int(10 ** (x - exp) * (1 + 1e-12))
    return f"1e{exp + 1}" if digit == 10 else f"{digit}e{exp}"


def entry_lines(primes):
    """(data/ line, data_pretty/ line) for some exponents, from the state main() leaves in _EX and _EXTERNAL."""
    lines = []
    for p in primes:
        out, pretty = entry(p, _EX.get(p, {"factors": set(), "tf": None}), _EXTERNAL)
        lines.append((f'"{p}": {json.dumps(out, separators=(", ", ": "))}', pretty))
    return lines


def main():
    with open(os.path.join(m4p.REPO, "config.json")) as fh:
        config = json.load(fh)
    p_max, shard = config["p_max"], config["shard_size"]
    start = time.time()
    ex = load_imports()
    apply_events(ex)
    external = load_external()
    primes = list(sympy.primerange(3, p_max + 1))
    stray = sorted(p for p in ex if p > p_max or not sympy.isprime(p))
    if stray:
        raise SystemExit(f"data for exponents outside the primes up to p_max={p_max}: {stray[:10]}")
    os.makedirs(DATA, exist_ok=True)
    global _EX, _EXTERNAL
    _EX, _EXTERNAL = ex, external
    chunks = [primes[i:i + CHUNK] for i in range(0, len(primes), CHUNK)]
    # Forked workers share ex and external; results come back in order.
    with multiprocessing.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        lines = [line for chunk in pool.imap(entry_lines, chunks) for line in chunk]
    os.makedirs(PRETTY, exist_ok=True)
    for lo in range(0, primes[-1] + 1, shard):
        hi = lo + shard - 1
        shard_lines = [line for p, line in zip(primes, lines) if lo <= p <= hi]
        path = os.path.join(DATA, f"{lo:06d}-{hi:06d}.json")
        with open(path + ".tmp", "w") as fh:
            fh.write("{\n" + ",\n".join(line for line, _ in shard_lines) + "\n}\n")
        os.replace(path + ".tmp", path)
        path = os.path.join(PRETTY, f"{lo:06d}-{hi:06d}.txt")
        with open(path + ".tmp", "w") as fh:
            fh.write(PRETTY_HEADER + "\n" + "".join(pretty + "\n" for _, pretty in shard_lines))
        os.replace(path + ".tmp", path)
        print(f"{lo:06d}-{hi:06d}: {len(shard_lines)} exponents ({time.time() - start:.0f} s)", flush=True)
    stats.main()


if __name__ == "__main__":
    sys.exit(main())
