"""The cost of each kind of work on this machine, and the expected narrowing of log4(1 - phi/N) it buys.

A piece of work is worth the expected drop in Var(log4) from learning its outcome, under the model in m4p.py.
`next_steps` gives, for one exponent, the next piece of trial factoring, P-1 and ECM and how fast each narrows log4's
standard deviation; build.py writes it into data/, and job planners kept outside the database use the same functions.
"""
import math

import numpy as np

import m4p

# M4P mfaktc on an RTX 4090: one bit level at 2^60 for p = 189223 takes 19 s, scaling as 2^b / p, plus a fixed
# cost per job (one Factor= line, however many levels it spans). mfaktc picks one kernel per job: one starting at
# 2^BARRETT_BITS or above runs barrett76, BARRETT_SPEED times the time of the 75bit kernel used below it. Measured
# over 153k jobs in Dec 2026.
REF_SECONDS, REF_BITS, REF_P = 19.0, 60, 189223
JOB_SECONDS = 0.3
BARRETT_BITS, BARRETT_SPEED = 64, 0.68
MAX_BITS = 95
# CPU work runs one job per core on this many cores; the GPU runs one TF job at a time.
CORES = 16
# P-1 runs with at most PM1_HIGH_MEM_WORKERS workers in stage 2 at once, each with PM1_MEMORY_MB: more than about 10
# concurrent stage 2s saturate the memory bandwidth, while stage 1 is unaffected by them.
PM1_HIGH_MEM_WORKERS = 10
PM1_MEMORY_MB = 8000
# mprime 30.19 P-1 on a Ryzen 9 9950X (96 GB DDR5-3600) with 16 workers, all allowed stage 2 at once with 5000 MB
# each, per core, for a number 2^n±1: power laws fitted to 116 runs on 2^p+1 and 2^(2p)+1 (n 100k-1.9M, B2 5e7-5e10;
# rms error 1.1x stage 1, 1.5x stage 2), as (seconds at n = 1e6, exponent of n, exponent of the bound). Stage 1 per
# 1e5 of B1, stage-2 setup and stage 2 at B2 = 1e9. At 1000 MB per worker stage 2 grew as n^1.77 B2^0.99: the memory
# held too few residues.
PM1_STAGE1 = (7.18, 1.110)
PM1_INIT = (7.05, 0.358, 0.204)
PM1_STAGE2 = (110.0, 1.434, 0.876)
PM1_NUMBERS = ("W", "LA")
# mprime refuses B1 below 50000.
PM1_MIN_B1 = 50000
PM1_LADDER = [(5e4, 5e7), (1.5e5, 3e8), (5e5, 2e9), (1.5e6, 1.5e10), (5e6, 5e10)]
# mprime 30.19 ECM with 16 workers: stage 1 is this many times P-1's stage 1 at the same n and B1; stage 2 / stage 1
# and mprime's B2 / B1 as (value at n = 1e6 and B1 = 1e6, exponent of B1, exponent of n). Stage 1 and stage 2 are
# fitted to 7.7k curves at 8000 MB each with MaxHighMemWorkers=10 (n 2e5-1.8e6, B1 5e4-2.65e5); B2 to ~44k curves
# at 1500 MB (n 20k-400k, B1 5e4-4.4e6), which cover larger B1.
ECM_STAGE1_VS_PM1 = 9.5
ECM_S2_RATIO = (0.378, -0.221, -0.150)
ECM_B2_RATIO = (736.0, 0.262, -0.323)
ECM_NUMBERS = ("W", "LA")
ECM_MIN_B1 = 50000
# GMP-ECM's B1 for each t-level; a step from t_d runs at the B1 of t_(d+5).
B1_FOR_T = [(20, 11e3), (25, 5e4), (30, 25e4), (35, 1e6), (40, 3e6), (45, 11e6), (50, 43e6), (55, 11e7), (60, 26e7),
            (65, 85e7)]
# A piece of work finding a factor is summarised by its smallest find in each of this many bins of size.
FIND_STRATA = 24
DOUBLE_DIGITS = 20


# ---- Costs ---------------------------------------------------------------------------------------------------
def level_seconds(p, b):
    """GPU-seconds of sieving work to trial factor p over [2^b, 2^(b+1)) on the 75bit kernel, without the job cost."""
    return REF_SECONDS * 2.0 ** (b - REF_BITS) * REF_P / p


def tf_hours(p, lo, hi):
    """GPU-hours of one mfaktc job trial factoring p over [2^lo, 2^hi)."""
    speed = BARRETT_SPEED if lo >= BARRETT_BITS else 1.0
    return (JOB_SECONDS + speed * sum(level_seconds(p, b) for b in range(lo, hi))) / 3600


def tf_step_bits(p, depth):
    """Where the next TF job from depth should stop: at least one level, then on while each further level's work is
    below the job cost (so it rides along nearly free), never crossing BARRETT_BITS (the job above it runs the faster
    kernel) or MAX_BITS."""
    hi = depth + 1
    while hi < MAX_BITS and hi != BARRETT_BITS and level_seconds(p, hi) < JOB_SECONDS:
        hi += 1
    return hi


def pm1_hours(p, number, b1, b2):
    """Predicted core-hours of one P-1 run with every core busy."""
    m = m4p.NUMBER_FORMS[number][0] * p / 1e6
    seconds = PM1_STAGE1[0] * m ** PM1_STAGE1[1] * b1 / 1e5
    if b2 > b1:
        seconds += PM1_INIT[0] * m ** PM1_INIT[1] * (b2 / 1e9) ** PM1_INIT[2]
        seconds += PM1_STAGE2[0] * m ** PM1_STAGE2[1] * (b2 / 1e9) ** PM1_STAGE2[2]
    return seconds / 3600


def ecm_b2(p, number, b1):
    """The B2 mprime picks for an ECM curve at b1."""
    m = m4p.NUMBER_FORMS[number][0] * p / 1e6
    return b1 * ECM_B2_RATIO[0] * (b1 / 1e6) ** ECM_B2_RATIO[1] * m ** ECM_B2_RATIO[2]


def ecm_hours(p, number, b1):
    """Predicted core-hours of one ECM curve (mprime's B2) with every core busy."""
    m = m4p.NUMBER_FORMS[number][0] * p / 1e6
    s1 = ECM_STAGE1_VS_PM1 * PM1_STAGE1[0] * m ** PM1_STAGE1[1] * b1 / 1e5
    return s1 * (1 + ECM_S2_RATIO[0] * (b1 / 1e6) ** ECM_S2_RATIO[1] * m ** ECM_S2_RATIO[2]) / 3600


# ---- Values --------------------------------------------------------------------------------------------------
def value_grid(p, log_prod, any_known, lo_bits):
    """Digit sizes above 2^lo_bits whose factors can still change log4 in double precision."""
    grid = m4p.digit_grid(p, lo_bits)
    if any_known:
        grid = grid[grid < math.log10(-1 / log_prod) + DOUBLE_DIGITS]
    return grid


def outcome_value(p, grid, log_prod, any_known, lam_found, lam_missed):
    """Expected drop in Var(log4) from a piece of work that finds the factors of intensity lam_found and misses
    those of lam_missed (independent Poisson processes). The variance it explains is the spread of the mean over
    the missed factors between outcomes: nothing found (probability e^-mu), or a smallest find in each of
    FIND_STRATA bins geometric in digits, taken at the bin's median with the bin's exact probability (larger finds
    beside it barely move log4)."""
    if not grid.size:
        return 0.0
    cum = np.concatenate([[0.0], np.cumsum(lam_found[:-1]) * m4p.STEP])
    mu = cum[-1]
    if mu <= 0.0:
        return 0.0
    missed, weight = m4p.sample_hidden(np.random.default_rng(p), grid, lam_missed)
    edges = np.interp(np.geomspace(grid[0], grid[-1], FIND_STRATA + 1), grid, cum)
    a, b = edges[:-1][edges[1:] > edges[:-1]], edges[1:][edges[1:] > edges[:-1]]
    digits = np.interp(a - np.log1p(0.5 * np.expm1(a - b)), cum, grid)
    found = np.concatenate([[0.0], 10.0 ** -digits])
    prob = np.concatenate([[math.exp(-mu)], np.exp(-a) - np.exp(-b)])
    means = np.array([weight @ m4p.log4_with_hidden(log_prod, missed + s, any_known) for s in found])
    overall = prob @ means
    return float(prob @ (means - overall) ** 2)


class Unknowns:
    """An exponent's undiscovered factors on its value grid above 2^lo_bits: each part's P-1 miss chance and
    intensity after its TF depth, ECM work and P-1 runs. Shared by the value of every kind of work."""

    def __init__(self, p, factors_log_prod, any_known, lo_bits, work, tf, pm1):
        self.p, self.log_prod, self.any_known = p, factors_log_prod, any_known
        self.grid = value_grid(p, factors_log_prod, any_known, lo_bits)
        self.miss = {part: m4p.pm1_miss(p, part, self.grid, pm1.get(part, [])) for part in m4p.PARTS}
        self.lam = {part: m4p.intensity(self.grid, work.get(part, 0.0)) * self.miss[part]
                    * (self.grid >= tf[part] * math.log10(2)) for part in m4p.PARTS}
        self.total = sum(self.lam.values())

    def value(self, lam_found):
        return outcome_value(self.p, self.grid, self.log_prod, self.any_known, lam_found, self.total - lam_found)

    def tf_value(self, lo, hi):
        """Trial factoring over [2^lo, 2^hi); lo at or above the grid's lo_bits."""
        return self.value(self.total * (self.grid < hi * math.log10(2)) * (self.grid >= lo * math.log10(2)))

    def pm1_value(self, number, b1, b2):
        """P-1 with (b1, b2) on `number`: it finds what the recorded P-1 runs on those parts did not."""
        lam_found = np.zeros_like(self.grid)
        new = {}
        for part in m4p.NUMBERS[number]:
            mult = m4p.PM1_K_MULT[part]
            if mult not in new:
                new[mult] = m4p.pm1_find_prob(self.p, part, self.grid, b1, b2)
            old = 1.0 - self.miss[part]
            lam_found += self.lam[part] * np.clip((new[mult] - old) / np.maximum(self.miss[part], 1e-300), 0.0, 1.0)
        return self.value(lam_found)

    def ecm_value(self, number, added):
        """`added` ECM work on `number`, after the work already done."""
        caught = -np.expm1(-added / np.exp(m4p.log_cost(self.grid)))
        return self.value(sum(self.lam[part] for part in m4p.NUMBERS[number]) * caught)


def tf_value(p, log_prod, any_known, lo, hi, work, tf, pm1):
    """Expected drop in Var(log4(1 - phi/N)) from trial factoring p over [2^lo, 2^hi), with all factors below 2^lo
    known, and those of each part below 2^tf[part] (a deeper search of that part alone)."""
    return Unknowns(p, log_prod, any_known, lo, work, tf, pm1).tf_value(lo, hi)


def pm1_value(p, log_prod, any_known, work, tf, pm1, number, b1, b2):
    """Expected drop in Var(log4(1 - phi/N)) from P-1 with (b1, b2) on `number`, after the work already done."""
    return Unknowns(p, log_prod, any_known, min(tf.values()), work, tf, pm1).pm1_value(number, b1, b2)


def ecm_value(p, log_prod, any_known, work, tf, pm1, number, added):
    """Expected drop in Var(log4(1 - phi/N)) from `added` ECM work on `number`, after the work already done."""
    return Unknowns(p, log_prod, any_known, min(tf.values()), work, tf, pm1).ecm_value(number, added)


# ---- The next step of each kind -----------------------------------------------------------------------------
def first_rung(number, pm1):
    """The first P-1 ladder rung not covered by a recorded run on the number's parts."""
    runs = [r for part in m4p.NUMBERS[number] for r in pm1.get(part, [])]
    return next((i for i, (b1, b2) in enumerate(PM1_LADDER)
                 if not any(rb1 >= b1 and rb2 >= b2 for rb1, rb2 in runs)), len(PM1_LADDER))


def ecm_step(p, number, work, tf):
    """(B1, curves, added work) raising the number's least-searched part by one t-level digit, from the larger of
    its ECM t-level and its TF depth, at the B1 for five digits further."""
    parts = m4p.NUMBERS[number]
    w = min(work.get(part, 0.0) for part in parts)
    t = max(m4p.t_for_work(w) if w > 0 else 0.0, min(tf[part] for part in parts) * math.log10(2))
    b1 = max(ECM_MIN_B1, float(np.exp(np.interp(t + 5, [d for d, _ in B1_FOR_T],
                                                np.log([b for _, b in B1_FOR_T])))))
    b1 = round(b1, -3)
    per_curve = m4p.curve_work(b1, ecm_b2(p, number, b1), 1)
    curves = max(1, math.ceil((m4p.work_for_t(t + 1) - w) / per_curve))
    return b1, curves, curves * per_curve


def next_steps(p, factors, work, tf, depth, pm1, sd):
    """The next step of each kind for p, each as [rate, hours, what]: rate is the first-order drop in log4's sd per
    hour of the machine's whole resource for that kind (the GPU for TF, all CORES cores for P-1 and ECM), hours the
    job's own GPU- or core-hours. Kinds with nothing left to do are left out. depth: the TF depth of p (all parts).
    TF (one job, see tf_step_bits): [rate, hours, bits to reach]; P-1: [rate, hours, number, B1, B2];
    ECM: [rate, hours, number, B1, curves]."""
    if sd <= 0:
        return {}
    unknowns = Unknowns(p, sum(math.log1p(-1 / q) for q in factors), bool(factors), depth, work, tf, pm1)

    def rate(var_drop, hours, cores):
        return var_drop / (2 * sd) / hours * cores

    out = {}
    if depth < MAX_BITS:
        hi = tf_step_bits(p, depth)
        hours = tf_hours(p, depth, hi)
        out["tf"] = [rate(unknowns.tf_value(depth, hi), hours, 1), hours, hi]
    steps = []
    for number in PM1_NUMBERS:
        i = first_rung(number, pm1)
        if i < len(PM1_LADDER):
            b1, b2 = PM1_LADDER[i]
            hours = pm1_hours(p, number, b1, b2)
            steps.append([rate(unknowns.pm1_value(number, b1, b2), hours, CORES), hours, number, int(b1), int(b2)])
    if steps:
        out["pm1"] = max(steps, key=lambda s: s[0])
    steps = []
    for number in ECM_NUMBERS:
        b1, curves, added = ecm_step(p, number, work, tf)
        hours = curves * ecm_hours(p, number, b1)
        steps.append([rate(unknowns.ecm_value(number, added), hours, CORES), hours, number, int(b1), curves])
    out["ecm"] = max(steps, key=lambda s: s[0])
    return out
