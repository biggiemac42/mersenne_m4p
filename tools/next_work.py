"""Pick the trial-factoring bit levels expected to narrow log4(1 - phi/N) the most per GPU-hour.

  next_work.py <gpu_hours> <jobs.csv> [--p-min P] [--p-max P]

The value of a level [2^b, 2^(b+1)) is the expected drop in Var(log4(1 - phi/N)) from learning which factors it
holds, under the model in m4p.py; values add across exponents. Levels are picked greedily by value per predicted
GPU-hour until the budget is spent, each exponent's next level assuming the ones before it find nothing. jobs.csv
(p,bit_min,bit_max, adjacent levels merged) is the input of `tf_run.py prepare`. Record finished runs
(`tf_run.py record`) and rebuild data/ before asking again, or the same levels come back.
"""
import argparse
import csv
import heapq
import json
import math
import os

import numpy as np
import sympy

import build
import m4p

# M4P mfaktc on an RTX 4090: one bit level at 2^60 for p = 189223 takes 19 s, scaling as 2^b / p, plus a fixed
# cost per job.
REF_SECONDS, REF_BITS, REF_P = 19.0, 60, 189223
JOB_SECONDS = 0.25
MIN_EXPONENT = 1000
MAX_BITS = 95
# A level finding a factor is summarised by one factor at each of this many equally likely sizes.
SIZES_PER_LEVEL = 8
DOUBLE_DIGITS = 20


def level_hours(p, b):
    return (REF_SECONDS * 2.0 ** (b - REF_BITS) * REF_P / p + JOB_SECONDS) / 3600


def level_value(p, log_prod, any_known, b, work):
    """Expected drop in Var(log4(1 - phi/N)) from trial factoring p over [2^b, 2^(b+1)), with all factors below 2^b
    known.

    The unknown factors inside the level and above it are independent Poisson processes, so the variance explained
    by the level's outcome is the spread of the mean over the factors above, between outcomes: none found
    (probability e^-mu), or one found at each of SIZES_PER_LEVEL quantiles of the level's intensity (two or more
    are rare enough to fold into one)."""
    grid = m4p.digit_grid(p, b)
    if any_known:
        # Factors this much smaller than the known ones' sum of 1/q do not change it in double precision.
        grid = grid[grid < math.log10(-1 / log_prod) + DOUBLE_DIGITS]
    lam = sum(m4p.intensity(grid, work.get(part, 0.0)) for part in m4p.PARTS)
    inside = grid < (b + 1) * math.log10(2)
    cdf = np.cumsum(lam[inside])
    # ECM can have made a factor in the level all but impossible.
    if not cdf.size or cdf[-1] == 0.0:
        return 0.0
    above = np.zeros(m4p.WORLDS)
    if not inside.all():
        above = m4p.sample_hidden(np.random.default_rng(p), grid[~inside], lam[~inside])
    mu = cdf[-1] * m4p.STEP
    digits = np.interp((np.arange(SIZES_PER_LEVEL) + 0.5) / SIZES_PER_LEVEL, cdf / cdf[-1], grid[inside])
    found = np.concatenate([[0.0], 10.0 ** -digits])
    prob = np.concatenate([[math.exp(-mu)], np.full(SIZES_PER_LEVEL, -math.expm1(-mu) / SIZES_PER_LEVEL)])
    means = np.array([m4p.log4_with_hidden(log_prod, above + s, any_known).mean() for s in found])
    overall = prob @ means
    return float(prob @ (means - overall) ** 2)


class Exponent:
    def __init__(self, p, e, gimps_ecm):
        _, factors, self.work = build.model_inputs(p, e, gimps_ecm)
        self.p, self.depth = p, m4p.tf_depth(p, e["tf"])
        self.start = self.depth
        self.log_prod = sum(math.log1p(-1 / q) for q in factors)
        self.any_known = bool(factors)

    def next_level(self):
        """(value per GPU-hour, value, hours) of the next unplanned level."""
        value = level_value(self.p, self.log_prod, self.any_known, self.depth, self.work)
        hours = level_hours(self.p, self.depth)
        return value / hours, value, hours


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu_hours", type=float)
    ap.add_argument("jobs_csv")
    ap.add_argument("--p-min", type=int, default=MIN_EXPONENT)
    ap.add_argument("--p-max", type=int)
    a = ap.parse_args()
    if a.p_min < MIN_EXPONENT:
        raise SystemExit(f"tf_run.py does not support exponents below {MIN_EXPONENT}")
    with open(os.path.join(m4p.REPO, "config.json")) as fh:
        p_max = min(a.p_max or math.inf, json.load(fh)["p_max"])
    ex = build.load_imports()
    build.apply_events(ex)
    gimps_ecm = build.load_gimps_ecm()
    exps = {p: Exponent(p, ex.get(p, {"factors": set(), "tf": None}), gimps_ecm)
            for p in sympy.primerange(a.p_min, p_max + 1)}
    exps = {p: x for p, x in exps.items() if x.depth < MAX_BITS}
    heap = []
    for p, x in exps.items():
        rate, value, hours = x.next_level()
        heap.append((-rate, p, value, hours))
    heapq.heapify(heap)

    spent, gain, picked = 0.0, 0.0, {}
    while heap:
        _, p, value, hours = heap[0]
        if spent + hours > a.gpu_hours:
            break
        heapq.heappop(heap)
        x = exps[p]
        spent, gain = spent + hours, gain + value
        picked[p] = picked.get(p, 0.0) + value
        x.depth += 1
        if x.depth < MAX_BITS:
            rate, value, hours = x.next_level()
            heapq.heappush(heap, (-rate, p, value, hours))

    jobs = sorted((p, exps[p].start, exps[p].depth) for p in picked)
    with open(a.jobs_csv, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["p", "bit_min", "bit_max"])
        w.writerows(jobs)
    levels = sum(hi - lo for _, lo, hi in jobs)
    print(f"{len(jobs)} jobs, {levels} bit levels, {spent:.2f} GPU-h predicted -> {a.jobs_csv}")
    print(f"expected drop in summed Var(log4): {gain:.4g}")
    print("largest expected drops:")
    for p in sorted(picked, key=picked.get, reverse=True)[:10]:
        x = exps[p]
        hours = sum(level_hours(p, b) for b in range(x.start, x.depth))
        print(f"  p={p}: bits {x.start}-{x.depth}, {hours:.3f} GPU-h, Var drop {picked[p]:.4g}")


if __name__ == "__main__":
    main()
