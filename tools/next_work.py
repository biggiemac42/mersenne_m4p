"""Pick the trial-factoring bit levels (GPU) and P-1 runs (CPU) expected to narrow log4(1 - phi/N) the most per hour.

  next_work.py <gpu_hours> <jobs.csv> [--core-hours H --pm1-jobs pm1.csv] [--p-min P] [--p-max P]

The value of a piece of work is the expected drop in Var(log4(1 - phi/N)) from learning its outcome, under the
model in m4p.py; values add across exponents. TF levels [2^b, 2^(b+1)) and P-1 runs (on 2^p+1 and 2^(2p)+1, up a
ladder of bounds; M is left to GIMPS) are each picked greedily by value per hour of their own resource (GPU-hours,
core-hours) until its budget is spent, each exponent's next piece assuming the ones before it find nothing. The two
plans start from the same recorded state and ignore each other. jobs.csv (p,bit_min,bit_max, adjacent levels merged)
is the input of `tf_run.py prepare`; pm1.csv (p,number,b1,b2, the largest bounds picked per number) that of
`pm1_run.py prepare`. Record finished runs and rebuild data/ before asking again, or the same work comes back.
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
# mprime 30.19 P-1 on a Ryzen 9 9950X with 16 workers at 1000 MB each, per core at p = 665897: stage-1 seconds per
# 1e5 of B1, stage-2 seconds per 1e9 of B2, stage-2 setup seconds, all scaling as p. W and LA are an idle one-core
# measurement scaled to a 16-worker pass's reported times (1.65x and 2.03x); M and MW are taken from the numbers of
# their size, ALL from the ECM cost ratio of 2^(4p)-1 to 2^(2p)+1.
PM1_REF_P = 665897
PM1_SECONDS = {"M": (6.24, 33.0, 4.95), "W": (6.24, 33.0, 4.95), "LA": (19.6, 152.0, 12.2),
               "MW": (19.6, 152.0, 12.2), "ALL": (40.6, 315.0, 24.4)}
PM1_NUMBERS = ("W", "LA")
# mprime refuses B1 below 50000.
PM1_MIN_B1 = 50000
PM1_LADDER = [(5e4, 5e7), (1.5e5, 3e8), (5e5, 2e9), (1.5e6, 1.5e10), (5e6, 5e10)]
# A piece of work finding a factor is summarised by its smallest find at each of this many equally likely sizes.
SIZES_PER_LEVEL = 8
DOUBLE_DIGITS = 20


def level_hours(p, b):
    return (REF_SECONDS * 2.0 ** (b - REF_BITS) * REF_P / p + JOB_SECONDS) / 3600


def pm1_hours(p, number, b1, b2):
    """Predicted core-hours of one P-1 run with every core busy."""
    s1, s2, init = PM1_SECONDS[number]
    seconds = s1 * b1 / 1e5 + (init + s2 * (b2 - b1) / 1e9 if b2 > b1 else 0.0)
    return seconds * p / PM1_REF_P / 3600


def value_grid(p, log_prod, any_known, lo_bits):
    """Digit sizes above 2^lo_bits whose factors can still change log4 in double precision."""
    grid = m4p.digit_grid(p, lo_bits)
    if any_known:
        grid = grid[grid < math.log10(-1 / log_prod) + DOUBLE_DIGITS]
    return grid


def outcome_value(p, grid, log_prod, any_known, lam_found, lam_missed):
    """Expected drop in Var(log4) from a piece of work that finds the factors of intensity lam_found and misses
    those of lam_missed (independent Poisson processes). The variance it explains is the spread of the mean over
    the missed factors between outcomes: nothing found (probability e^-mu), or a smallest find at each of
    SIZES_PER_LEVEL quantiles (larger finds beside it barely move log4)."""
    cdf = np.cumsum(lam_found) * m4p.STEP
    if not cdf.size or cdf[-1] <= 0.0:
        return 0.0
    mu = cdf[-1]
    missed = m4p.sample_hidden(np.random.default_rng(p), grid, lam_missed)
    first = -np.expm1(-cdf) / -math.expm1(-mu)
    digits = np.interp((np.arange(SIZES_PER_LEVEL) + 0.5) / SIZES_PER_LEVEL, first, grid)
    found = np.concatenate([[0.0], 10.0 ** -digits])
    prob = np.concatenate([[math.exp(-mu)], np.full(SIZES_PER_LEVEL, -math.expm1(-mu) / SIZES_PER_LEVEL)])
    means = np.array([m4p.log4_with_hidden(log_prod, missed + s, any_known).mean() for s in found])
    overall = prob @ means
    return float(prob @ (means - overall) ** 2)


def part_lambdas(p, grid, work, tf, pm1):
    """Each part's unknown-factor intensity on grid, after its TF depth, ECM work and P-1 runs."""
    return {part: m4p.part_intensity(p, part, grid, work, pm1) * (grid >= tf[part] * math.log10(2))
            for part in m4p.PARTS}


def level_value(p, log_prod, any_known, b, work, tf, pm1):
    """Expected drop in Var(log4(1 - phi/N)) from trial factoring p over [2^b, 2^(b+1)), with all factors below 2^b
    known, and those of each part below 2^tf[part] (a deeper search of that part alone)."""
    grid = value_grid(p, log_prod, any_known, b)
    lam = sum(part_lambdas(p, grid, work, tf, pm1).values())
    inside = grid < (b + 1) * math.log10(2)
    return outcome_value(p, grid, log_prod, any_known, lam * inside, lam * ~inside)


def pm1_value(p, log_prod, any_known, work, tf, pm1, number, b1, b2):
    """Expected drop in Var(log4(1 - phi/N)) from P-1 with (b1, b2) on `number`, after the work already done; it
    finds what the earlier P-1 runs on those parts did not."""
    grid = value_grid(p, log_prod, any_known, min(tf.values()))
    lam = part_lambdas(p, grid, work, tf, pm1)
    lam_found = np.zeros_like(grid)
    for part in m4p.NUMBERS[number]:
        old = 1.0 - m4p.pm1_miss(p, part, grid, pm1.get(part, []))
        new = m4p.pm1_find_prob(p, part, grid, b1, b2)
        lam_found += lam[part] * np.clip((new - old) / np.maximum(1.0 - old, 1e-300), 0.0, 1.0)
    return outcome_value(p, grid, log_prod, any_known, lam_found, sum(lam.values()) - lam_found)


class Exponent:
    def __init__(self, p, e, external):
        _, factors, self.work, self.tf, self.pm1 = build.model_inputs(p, e, external)
        self.p, self.depth = p, m4p.tf_depth(p, e["tf"])
        self.start = self.depth
        self.log_prod = sum(math.log1p(-1 / q) for q in factors)
        self.any_known = bool(factors)
        # The P-1 plan's view: recorded runs plus the ones planned so far.
        self.pm1_plan = {part: list(runs) for part, runs in self.pm1.items()}
        self.pm1_rung = {number: self.first_rung(number) for number in PM1_NUMBERS}
        self.pm1_picked = {}

    def first_rung(self, number):
        """The first ladder rung not covered by a recorded run on the number's parts."""
        runs = [r for part in m4p.NUMBERS[number] for r in self.pm1.get(part, [])]
        return next((i for i, (b1, b2) in enumerate(PM1_LADDER)
                     if not any(rb1 >= b1 and rb2 >= b2 for rb1, rb2 in runs)), len(PM1_LADDER))

    def next_level(self):
        """(value per GPU-hour, value, hours) of the next unplanned level."""
        value = level_value(self.p, self.log_prod, self.any_known, self.depth, self.work, self.tf, self.pm1)
        hours = level_hours(self.p, self.depth)
        return value / hours, value, hours

    def next_pm1(self, number):
        """(value per core-hour, value, hours) of the number's next rung, or None past the top. A rung after one
        already planned costs only the difference: the larger run replaces the smaller."""
        i = self.pm1_rung[number]
        if i >= len(PM1_LADDER):
            return None
        b1, b2 = PM1_LADDER[i]
        value = pm1_value(self.p, self.log_prod, self.any_known, self.work, self.tf, self.pm1_plan, number, b1, b2)
        hours = pm1_hours(self.p, number, b1, b2)
        if number in self.pm1_picked:
            hours -= pm1_hours(self.p, number, *self.pm1_picked[number])
        return value / hours, value, hours

    def take_pm1(self, number):
        b1, b2 = PM1_LADDER[self.pm1_rung[number]]
        for part in m4p.NUMBERS[number]:
            self.pm1_plan.setdefault(part, []).append((b1, b2))
        self.pm1_picked[number] = (b1, b2)
        self.pm1_rung[number] += 1


def plan_tf(exps, budget):
    heap = []
    for p, x in exps.items():
        if x.depth < MAX_BITS:
            rate, value, hours = x.next_level()
            heap.append((-rate, p, value, hours))
    heapq.heapify(heap)
    spent, gain, picked = 0.0, 0.0, {}
    while heap:
        _, p, value, hours = heap[0]
        if spent + hours > budget:
            break
        heapq.heappop(heap)
        x = exps[p]
        spent, gain = spent + hours, gain + value
        picked[p] = picked.get(p, 0.0) + value
        x.depth += 1
        if x.depth < MAX_BITS:
            rate, value, hours = x.next_level()
            heapq.heappush(heap, (-rate, p, value, hours))
    return spent, gain, picked


def plan_pm1(exps, budget):
    heap = []
    for p, x in exps.items():
        for number in PM1_NUMBERS:
            nxt = x.next_pm1(number)
            if nxt and nxt[1] > 0:
                heap.append((-nxt[0], p, number, nxt[1], nxt[2]))
    heapq.heapify(heap)
    spent, gain, picked = 0.0, 0.0, {}
    while heap:
        _, p, number, value, hours = heap[0]
        if spent + hours > budget:
            break
        heapq.heappop(heap)
        x = exps[p]
        spent, gain = spent + hours, gain + value
        picked[p] = picked.get(p, 0.0) + value
        x.take_pm1(number)
        nxt = x.next_pm1(number)
        if nxt and nxt[1] > 0:
            heapq.heappush(heap, (-nxt[0], p, number, nxt[1], nxt[2]))
    return spent, gain, picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu_hours", type=float)
    ap.add_argument("jobs_csv")
    ap.add_argument("--core-hours", type=float, default=0.0)
    ap.add_argument("--pm1-jobs")
    ap.add_argument("--p-min", type=int, default=MIN_EXPONENT)
    ap.add_argument("--p-max", type=int)
    a = ap.parse_args()
    if a.p_min < MIN_EXPONENT:
        raise SystemExit(f"tf_run.py does not support exponents below {MIN_EXPONENT}")
    if a.core_hours > 0 and not a.pm1_jobs:
        raise SystemExit("--core-hours needs --pm1-jobs")
    with open(os.path.join(m4p.REPO, "config.json")) as fh:
        p_max = min(a.p_max or math.inf, json.load(fh)["p_max"])
    ex = build.load_imports()
    build.apply_events(ex)
    external = build.load_external()
    exps = {p: Exponent(p, ex.get(p, {"factors": set(), "tf": None}), external)
            for p in sympy.primerange(a.p_min, p_max + 1)}

    spent, gain, picked = plan_tf(exps, a.gpu_hours)
    jobs = sorted((p, exps[p].start, exps[p].depth) for p in picked)
    with open(a.jobs_csv, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["p", "bit_min", "bit_max"])
        w.writerows(jobs)
    levels = sum(hi - lo for _, lo, hi in jobs)
    print(f"TF: {len(jobs)} jobs, {levels} bit levels, {spent:.2f} GPU-h predicted -> {a.jobs_csv}")
    print(f"  expected drop in summed Var(log4): {gain:.4g}; largest:")
    for p in sorted(picked, key=picked.get, reverse=True)[:5]:
        x = exps[p]
        hours = sum(level_hours(p, b) for b in range(x.start, x.depth))
        print(f"    p={p}: bits {x.start}-{x.depth}, {hours:.3f} GPU-h, Var drop {picked[p]:.4g}")

    if a.core_hours > 0:
        spent, gain, picked = plan_pm1(exps, a.core_hours)
        rows = sorted((p, number, int(b1), int(b2)) for p in picked for number, (b1, b2) in
                      exps[p].pm1_picked.items())
        with open(a.pm1_jobs, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["p", "number", "b1", "b2"])
            w.writerows(rows)
        print(f"P-1: {len(rows)} runs on {len(picked)} exponents, {spent:.2f} core-h predicted -> {a.pm1_jobs}")
        print(f"  expected drop in summed Var(log4): {gain:.4g}; largest:")
        for p in sorted(picked, key=picked.get, reverse=True)[:5]:
            print(f"    p={p}: {exps[p].pm1_picked}, Var drop {picked[p]:.4g}")


if __name__ == "__main__":
    main()
