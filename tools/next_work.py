"""Pick the trial-factoring bit levels (GPU) and the P-1 runs and ECM curves (CPU) expected to narrow
log4(1 - phi/N) the most per hour.

  next_work.py <gpu_hours> <jobs.csv> [--core-hours H --cpu-jobs cpu.csv [--wall-hours T]] [--p-min P] [--p-max P]

The value of a piece of work is the expected drop in Var(log4(1 - phi/N)) from learning its outcome, under the
model in m4p.py; values add across exponents. TF levels [2^b, 2^(b+1)) are picked greedily by value per GPU-hour, and
P-1 runs (up a ladder of bounds) and ECM curves (a t-level digit at a time) on 2^p+1 and 2^(2p)+1 by value per
core-hour, each until its budget is spent; M is left to GIMPS. Each exponent's next piece assumes the ones before it
find nothing. The GPU and CPU plans start from the same recorded state and ignore each other.

jobs.csv (p,bit_min,bit_max, adjacent levels merged) is the input of `tf_run.py prepare`; cpu.csv
(kind,p,number,b1,b2,curves,rate) that of `cpu_run.py prepare`. mprime names save files by work type and n alone,
and cpu_run.py puts all lines in one mprime instance, so the CPU plan has at most one line per kind and number: P-1
at the largest bounds picked, ECM at the B1 of the deepest t-level digit picked on the number. rate is the line's
planned Var drop per core-hour. No line is planned longer than the wall time (default core_hours / CORES), since one
worker runs it alone. An ECM line ends at its first find, so a batch run to a deadline should plan more core-hours
than CORES x wall hours: finds free time for the lower-rate lines each worker runs last.
Record finished runs and rebuild data/ before asking again, or the same work comes back.
"""
import argparse
import csv
import heapq
import json
import math
import multiprocessing
import os

import sympy

import build
import m4p
from steps import (CORES, ECM_NUMBERS, MAX_BITS, PM1_LADDER, PM1_NUMBERS, ecm_b2, ecm_hours, ecm_step, ecm_value,
                   first_rung, level_hours, level_value, pm1_hours, pm1_value)

# tf_run.py does not support smaller exponents.
MIN_EXPONENT = 1000
CPU_PIECES = [("pm1", number) for number in PM1_NUMBERS] + [("ecm", number) for number in ECM_NUMBERS]
# Exponents per task of the parallel first valuation, and the state its forked workers read.
CHUNK = 200
_POOL = {}


class Exponent:
    def __init__(self, p, e, external):
        _, factors, self.work, self.tf, self.pm1 = build.model_inputs(p, e, external)
        self.p, self.depth = p, m4p.tf_depth(p, e["tf"])
        self.start = self.depth
        self.log_prod = sum(math.log1p(-1 / q) for q in factors)
        self.any_known = bool(factors)
        # The CPU plan's view: recorded P-1 runs and ECM work plus those planned so far.
        self.pm1_plan = {part: list(runs) for part, runs in self.pm1.items()}
        self.work_plan = dict(self.work)
        self.pm1_rung = {number: first_rung(number, self.pm1) for number in PM1_NUMBERS}
        self.pm1_picked = {}
        # {number: (b1, curves)}
        self.ecm_picked = {}
        # {(kind, number): Var drop of the line's picks}
        self.line_value = {}

    def next_level(self):
        """(value per GPU-hour, value, hours) of the next unplanned level."""
        value = level_value(self.p, self.log_prod, self.any_known, self.depth, self.work, self.tf, self.pm1)
        hours = level_hours(self.p, self.depth)
        return value / hours, value, hours

    def next_pm1(self, number, max_line_hours):
        """(value per core-hour, value, hours) of the number's next rung, or None past the top or past
        max_line_hours. A rung after one already planned costs only the difference: the larger run replaces the
        smaller."""
        i = self.pm1_rung[number]
        if i >= len(PM1_LADDER):
            return None
        b1, b2 = PM1_LADDER[i]
        hours = pm1_hours(self.p, number, b1, b2)
        if hours > max_line_hours:
            return None
        value = pm1_value(self.p, self.log_prod, self.any_known, self.work_plan, self.tf, self.pm1_plan, number, b1,
                          b2)
        if number in self.pm1_picked:
            hours -= pm1_hours(self.p, number, *self.pm1_picked[number])
        return value / hours, value, hours

    def take_pm1(self, number):
        b1, b2 = PM1_LADDER[self.pm1_rung[number]]
        for part in m4p.NUMBERS[number]:
            self.pm1_plan.setdefault(part, []).append((b1, b2))
        self.pm1_picked[number] = (b1, b2)
        self.pm1_rung[number] += 1

    def ecm_line(self, number, max_line_hours):
        """(B1, curves, added work, added hours) of the number's ECM line after one more t-level digit, or None if
        the line would outgrow max_line_hours. The whole line is rerun at the new digit's B1 (none of it has run),
        so the digit costs the difference: like P-1's larger run replacing the smaller."""
        b1, _, added = ecm_step(self.p, number, self.work_plan, self.tf)
        old_b1, old_curves = self.ecm_picked.get(number, (b1, 0))
        old_work = m4p.curve_work(old_b1, ecm_b2(self.p, number, old_b1), old_curves)
        curves = math.ceil((old_work + added) / m4p.curve_work(b1, ecm_b2(self.p, number, b1), 1))
        hours = curves * ecm_hours(self.p, number, b1)
        more = hours - old_curves * ecm_hours(self.p, number, old_b1)
        if hours > max_line_hours or more <= 0:
            return None
        return b1, curves, added, more

    def next_ecm(self, number, max_line_hours):
        """(value per core-hour, value, hours) of the number's next ECM digit, or None."""
        line = self.ecm_line(number, max_line_hours)
        if line is None:
            return None
        _, _, added, hours = line
        value = ecm_value(self.p, self.log_prod, self.any_known, self.work_plan, self.tf, self.pm1_plan, number,
                          added)
        return value / hours, value, hours

    def take_ecm(self, number, max_line_hours):
        b1, curves, added, _ = self.ecm_line(number, max_line_hours)
        for part in m4p.NUMBERS[number]:
            self.work_plan[part] = self.work_plan.get(part, 0.0) + added
        self.ecm_picked[number] = (b1, curves)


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


def cpu_entry(x, kind, number, max_line_hours, count):
    """Heap entry of the next piece of `kind` on `number` for x, valued after x's first `count` picks, or None."""
    step = x.next_pm1(number, max_line_hours) if kind == "pm1" else x.next_ecm(number, max_line_hours)
    return (-step[0], x.p, kind, number, step[1], step[2], count) if step and step[1] > 0 else None


def _first_entries(ps):
    """Pool task: the first entries of some exponents, from the state plan_cpu leaves in _POOL."""
    return [e for p in ps for kind, number in CPU_PIECES
            if (e := cpu_entry(_POOL["exps"][p], kind, number, _POOL["max_line_hours"], 0))]


def plan_cpu(exps, budget, max_line_hours):
    """Greedy P-1 and ECM picks within `budget` core-hours, no line longer than max_line_hours; returns (spent, gain,
    {p: gain}, {kind: core-hours})."""
    _POOL.update(exps=exps, max_line_hours=max_line_hours)
    ps = list(exps)
    # Forked workers share exps; the picks below change it and stay in this process.
    with multiprocessing.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        heap = [e for es in pool.imap_unordered(_first_entries, [ps[i:i + CHUNK] for i in range(0, len(ps), CHUNK)])
                for e in es]
    heapq.heapify(heap)
    # Entries carry the exponent's pick count when valued: a later pick on the exponent changes its unknowns (P-1 and
    # ECM on one number find the same factors), so an older entry is revalued when it reaches the top.
    picks = {p: 0 for p in exps}

    def entry(x, kind, number):
        return cpu_entry(x, kind, number, max_line_hours, picks[x.p])

    spent, gain, picked, by_kind = 0.0, 0.0, {}, {"pm1": 0.0, "ecm": 0.0}
    while heap:
        _, p, kind, number, value, hours, count = heapq.heappop(heap)
        x = exps[p]
        if count != picks[p]:
            if e := entry(x, kind, number):
                heapq.heappush(heap, e)
            continue
        if spent + hours > budget:
            break
        spent, gain = spent + hours, gain + value
        by_kind[kind] += hours
        picked[p] = picked.get(p, 0.0) + value
        x.line_value[(kind, number)] = x.line_value.get((kind, number), 0.0) + value
        if kind == "pm1":
            x.take_pm1(number)
        else:
            x.take_ecm(number, max_line_hours)
        picks[p] += 1
        if e := entry(x, kind, number):
            heapq.heappush(heap, e)
    return spent, gain, picked, by_kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu_hours", type=float)
    ap.add_argument("jobs_csv")
    ap.add_argument("--core-hours", type=float, default=0.0)
    ap.add_argument("--cpu-jobs")
    ap.add_argument("--wall-hours", type=float)
    ap.add_argument("--p-min", type=int, default=MIN_EXPONENT)
    ap.add_argument("--p-max", type=int)
    a = ap.parse_args()
    if a.p_min < MIN_EXPONENT:
        raise SystemExit(f"tf_run.py does not support exponents below {MIN_EXPONENT}")
    if a.core_hours > 0 and not a.cpu_jobs:
        raise SystemExit("--core-hours needs --cpu-jobs")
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
        spent, gain, picked, by_kind = plan_cpu(exps, a.core_hours, a.wall_hours or a.core_hours / CORES)
        rows = []
        for p in picked:
            x = exps[p]
            for number, (b1, b2) in x.pm1_picked.items():
                rate = x.line_value[("pm1", number)] / pm1_hours(p, number, b1, b2)
                rows.append(("pm1", p, number, int(b1), int(b2), "", f"{rate:.4g}"))
            for number, (b1, curves) in x.ecm_picked.items():
                rate = x.line_value[("ecm", number)] / (curves * ecm_hours(p, number, b1))
                rows.append(("ecm", p, number, int(b1), "", curves, f"{rate:.4g}"))
        rows.sort(key=lambda r: (r[1], r[0], r[2]))
        with open(a.cpu_jobs, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["kind", "p", "number", "b1", "b2", "curves", "rate"])
            w.writerows(rows)
        counts = {kind: sum(1 for r in rows if r[0] == kind) for kind in by_kind}
        print(f"CPU: {counts['pm1']} P-1 runs ({by_kind['pm1']:.1f} core-h) and {counts['ecm']} ECM lines "
              f"({by_kind['ecm']:.1f} core-h) on {len(picked)} exponents -> {a.cpu_jobs}")
        print(f"  expected drop in summed Var(log4): {gain:.4g}; largest:")
        for p in sorted(picked, key=picked.get, reverse=True)[:5]:
            print(f"    p={p}: P-1 {exps[p].pm1_picked}, ECM {exps[p].ecm_picked}, Var drop {picked[p]:.4g}")


if __name__ == "__main__":
    main()
