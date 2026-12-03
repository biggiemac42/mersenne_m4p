"""Shared definitions for the M4P database: parts, factor checks, ECM effort, the phi model and the event logs.

N = (2^(4p) - 1) / 15 = M * W * L * A with M = 2^p - 1, W = (2^p + 1) / 3 and L, A the Aurifeuillian halves of
4^p + 1 = (2^p - 2^h + 1)(2^p + 2^h + 1), h = (p + 1) / 2. The tracked quantity is log4(1 - phi(N)/N) over the
prime factors of N other than 3 and 5.
"""
import datetime
import glob
import json
import math
import os

import numpy as np
import sympy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = ("M", "W", "L", "A")
# Numbers ECM can run on, and the parts each one covers.
ECM_NUMBERS = {"M": "M", "W": "W", "LA": "LA", "MW": "MW", "ALL": "MWLA"}
# Factors at or above 2^(ceil(log2(p * q0)) + 20) change log4(1 - phi/N) by < ~2^-20 / p relative and are omitted.
CUTOFF_EXTRA_BITS = 20


def part_of(p, q):
    """The part of N that the prime q divides; ValueError if it divides none."""
    two_p = pow(2, p, q)
    if two_p == 1:
        return "M"
    if two_p == q - 1:
        return "W"
    two_h = pow(2, (p + 1) // 2, q)
    if (two_p - two_h + 1) % q == 0:
        return "L"
    if (two_p + two_h + 1) % q == 0:
        return "A"
    raise ValueError(f"{q} does not divide 2^(4*{p})-1")


def check_factor(p, q):
    """Return q's part after checking it is a prime factor of N other than 3 and 5."""
    if q in (3, 5) or q < 2 or pow(2, 4 * p, q) != 1:
        raise ValueError(f"p={p}: {q} is not a factor of (2^(4p)-1)/15 other than 3 and 5")
    if not sympy.isprime(q):
        raise ValueError(f"p={p}: {q} is not prime")
    return part_of(p, q)


def tf_depth(p, recorded):
    """The TF depth: the recorded one, or floor(log2(2p+1)) if higher, since every factor is 2kp+1 > 2p."""
    return max(recorded or 0, (2 * p + 1).bit_length() - 1)


def cutoff_bits(p, q0):
    return math.ceil(math.log2(p) + math.log2(q0)) + CUTOFF_EXTRA_BITS


# ---- ECM effort -------------------------------------------------------------------------------------------
# Effort is measured in B1*curves of curves with GMP-ECM's default B2 ("work"); a t-level d is the work whose
# expected number of curves finds a d-digit factor once (GMP-ECM 7 README table).
T_TABLE = [(20, 11e3 * 74), (25, 5e4 * 221), (30, 25e4 * 453), (35, 1e6 * 984), (40, 3e6 * 2541),
           (45, 11e6 * 4949), (50, 43e6 * 8266), (55, 11e7 * 20158), (60, 26e7 * 47173), (65, 85e7 * 77666)]
_TD = np.array([t for t, _ in T_TABLE], float)
_TC = np.log([c for _, c in T_TABLE])
# GMP-ECM default B2/B1 by B1.
GMP_B2_RATIO = [(11e3, 173), (5e4, 260), (2.5e5, 520), (1e6, 1000), (3e6, 1900), (11e6, 3180),
                (43e6, 5580), (11e7, 7090), (26e7, 12300)]


def log_cost(d):
    """ln(work) for a t_d: log-linear interpolation of T_TABLE, end slopes extrapolated."""
    d = np.asarray(d, float)
    lo = _TC[0] + (d - _TD[0]) * (_TC[1] - _TC[0]) / 5
    hi = _TC[-1] + (d - _TD[-1]) * (_TC[-1] - _TC[-2]) / 5
    return np.where(d < _TD[0], lo, np.where(d > _TD[-1], hi, np.interp(d, _TD, _TC)))


def work_for_t(t):
    return float(np.exp(log_cost(t)))


def t_for_work(w):
    grid = np.arange(10, 90, 0.01)
    return float(np.interp(math.log(w), log_cost(grid), grid))


def _loginterp(x, table):
    xs, ys = np.log([a for a, _ in table]), np.log([b for _, b in table])
    return float(np.exp(np.interp(math.log(x), xs, ys)))


def curve_work(b1, b2, curves):
    """Work of `curves` curves at (B1, B2); a curve's worth scales as (B2 / default B2)^0.25 (mprime's figures)."""
    return curves * b1 * ((b2 / b1) / _loginterp(b1, GMP_B2_RATIO)) ** 0.25


# ---- Model of log4(1 - phi/N) -----------------------------------------------------------------------------
# Unknown factors of each part form a Poisson process with intensity 1/d per decimal digit d (the GIMPS rule,
# ~1/b per bit level) above the TF depth, each missed by ECM with probability exp(-work / C(d)).
WORLDS = 4000
DMAX = 300.0
STEP = 0.01


def log4_one_minus(log_prod):
    """log4(1 - prod(1 - 1/q)) from log_prod = sum log1p(-1/q); -inf when there are no factors."""
    with np.errstate(divide="ignore"):
        return np.log(-np.expm1(log_prod)) / math.log(4)


def digit_grid(p, tf_bits):
    """Digit sizes, STEP apart, where an unknown factor can be; empty if none."""
    # Every factor is 2kp+1 > 2p, whatever the recorded depth.
    d_lo = max(tf_bits, math.log2(2 * p + 1)) * math.log10(2)
    # A part has about p bits; nothing hides above it.
    d_hi = min(DMAX, p * math.log10(2))
    return np.arange(d_lo, d_hi, STEP) if d_hi > d_lo else np.empty(0)


def intensity(grid, work):
    """Expected unknown factors of one part per digit at each grid point, after ECM `work` on that part."""
    return np.exp(-work / np.exp(log_cost(grid))) / grid


def sample_hidden(rng, grid, lam):
    """Sum of 10^-digits over a Poisson process with intensity lam on grid, in each of WORLDS worlds."""
    cdf = np.concatenate([[0.0], np.cumsum(lam[:-1] * STEP)])
    n = rng.poisson(cdf[-1], size=WORLDS)
    digits = np.interp(rng.uniform(0, cdf[-1], size=int(n.sum())), cdf, grid)
    return np.bincount(np.repeat(np.arange(WORLDS), n), weights=10.0 ** -digits, minlength=WORLDS)


def log4_with_hidden(log_prod, hidden, any_known):
    """log4(1 - phi/N) per world, given the known factors' log_prod and each world's hidden sum of 1/q."""
    # With no factor known or hidden below DMAX digits, 1 - phi/N is at most ~10^-DMAX.
    return log4_one_minus(log_prod - np.maximum(hidden, 0.0 if any_known else 10.0 ** -DMAX))


def model(p, factors, tf_bits, work):
    """(known, mean, sd) of log4(1 - phi/N): known from the listed factors alone; mean and sd over the model's
    unknown factors. factors: list of ints; work: {part: ECM work}."""
    log_prod = sum(math.log1p(-1 / q) for q in factors)
    known = float(log4_one_minus(log_prod)) if factors else None
    rng = np.random.default_rng(p)
    grid = digit_grid(p, tf_bits)
    hidden = np.zeros(WORLDS)
    if grid.size:
        for part in PARTS:
            hidden += sample_hidden(rng, grid, intensity(grid, work.get(part, 0.0)))
    y = log4_with_hidden(log_prod, hidden, bool(factors))
    return known, float(y.mean()), float(y.std())


# ---- Event logs ---------------------------------------------------------------------------------------------
# logs/<machine>/<YYYY-MM>.jsonl, append-only, one JSON event per line. Event kinds:
#   tf        {p, lo, hi, factors, by, at}            every candidate in [2^lo, 2^hi) tested; factors = primes found
#   factor    {p, q, by, at}                          a prime factor found by any means
#   ecm       {p, number, b1, b2, curves, by, at}     curves run on `number` (a key of ECM_NUMBERS)
#   ecm_work  {p, part, work, by, at}                 effort known only as a total (imports of older records)


def machine_name():
    path = os.path.join(REPO, ".machine")
    if not os.path.exists(path):
        raise SystemExit(f"write this machine's log name (e.g. 'gpu-box') into {path}")
    with open(path) as fh:
        return fh.read().strip()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_events(events):
    """Append events to this machine's log for each event's month."""
    by_month = {}
    for ev in events:
        by_month.setdefault(ev["at"][:7], []).append(ev)
    for month, evs in sorted(by_month.items()):
        d = os.path.join(REPO, "logs", machine_name())
        os.makedirs(d, exist_ok=True)
        text = "".join(json.dumps(ev, separators=(",", ":")) + "\n" for ev in evs).encode()
        # One O_APPEND write, so tools logging at the same time never interleave lines.
        fd = os.open(os.path.join(d, f"{month}.jsonl"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if os.write(fd, text) != len(text):
                raise OSError(f"short write to the {month} log")
        finally:
            os.close(fd)


def read_events():
    for path in sorted(glob.glob(os.path.join(REPO, "logs", "*", "*.jsonl"))):
        with open(path) as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        raise SystemExit(f"{path}:{n}: {e}")
