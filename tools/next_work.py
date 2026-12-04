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

import sympy

import build
import m4p
from steps import (MAX_BITS, PM1_LADDER, PM1_NUMBERS, first_rung, level_hours, level_value, pm1_hours,
                   pm1_value)

# tf_run.py does not support smaller exponents.
MIN_EXPONENT = 1000


class Exponent:
    def __init__(self, p, e, external):
        _, factors, self.work, self.tf, self.pm1 = build.model_inputs(p, e, external)
        self.p, self.depth = p, m4p.tf_depth(p, e["tf"])
        self.start = self.depth
        self.log_prod = sum(math.log1p(-1 / q) for q in factors)
        self.any_known = bool(factors)
        # The P-1 plan's view: recorded runs plus the ones planned so far.
        self.pm1_plan = {part: list(runs) for part, runs in self.pm1.items()}
        self.pm1_rung = {number: first_rung(number, self.pm1) for number in PM1_NUMBERS}
        self.pm1_picked = {}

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
