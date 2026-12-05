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
# Numbers ECM and P-1 run on, the parts each one covers, and its form 2^(mult*p) + c with the small factors of it
# that are not factors of N.
NUMBERS = {"M": "M", "W": "W", "LA": "LA", "MW": "MW", "ALL": "MWLA"}
NUMBER_FORMS = {"M": (1, -1, ()), "W": (1, 1, (3,)), "LA": (2, 1, (5,)), "MW": (2, -1, (3,)), "ALL": (4, -1, (3, 5))}


def number_of(n, c):
    """(p, number) for 2^n + c, the inverse of NUMBER_FORMS; ValueError if 2^n + c is none of them."""
    for number, (mult, sign, _) in NUMBER_FORMS.items():
        if sign == c and n % mult == 0 and (n // mult) % 2 == 1:
            return n // mult, number
    raise ValueError(f"2^{n}{c:+d} is not one of the numbers {sorted(NUMBERS)}")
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


def prime_factors(p, reported):
    """Primes of N (other than 3 and 5) in reported factors, which can be products of factors of different parts."""
    primes = set()
    for f in reported:
        q = int(f)
        if pow(2, 4 * p, q) != 1:
            raise SystemExit(f"p={p}: reported factor {q} does not divide 2^(4p)-1")
        primes.update(r for r in sympy.factorint(q) if r not in (3, 5))
    return sorted(primes)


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


# ---- P-1 ----------------------------------------------------------------------------------------------------
# mprime's P-1 on 2^n + c puts n in the stage-1 exponent, so it finds a factor q = 1 + mp*k of a part (mp = 2p for
# M and W, 4p for L and A) when k is B1-smooth but for one prime up to B2: probability
# rho(u) + integral_1^v rho(u - t) / t dt with u = ln k / ln B1, v = ln B2 / ln B1 (Dickman rho). The k of a prime
# factor is a little smoother than a random number's, so this is slightly low.
PM1_K_MULT = {"M": 2, "W": 2, "L": 4, "A": 4}
PM1_U_MAX = 16.0
_RHO_STEP = 1e-3
_RHO_U = np.arange(0.0, 40.0 + _RHO_STEP, _RHO_STEP)


def _dickman_rho():
    """rho = 1 on [0, 1] and rho'(u) = -rho(u - 1) / u, on _RHO_U."""
    rho = np.ones_like(_RHO_U)
    one = int(round(1 / _RHO_STEP))
    for i in range(one + 1, len(_RHO_U)):
        rho[i] = rho[i - 1] - _RHO_STEP * rho[i - 1 - one] / _RHO_U[i - 1]
    return np.maximum(rho, 0.0)


_RHO = _dickman_rho()


def pm1_find_prob(p, part, grid, b1, b2):
    """Chance that P-1 with bounds (b1, b2) on a number containing `part` finds a factor at each grid size."""
    ln_k = np.maximum(grid * math.log(10) - math.log(PM1_K_MULT[part] * p), 0.0)
    lb1 = math.log(b1)
    u = ln_k / lb1
    prob = np.zeros_like(grid)
    # Above PM1_U_MAX the chance is below ~1e-15 even counting stage 2: zero for the model.
    near = u < PM1_U_MAX
    un = u[near]
    t = np.linspace(1.0, max(1.0, math.log(b2) / lb1), 48)
    inner = np.interp(un[:, None] - t[None, :], _RHO_U, _RHO, right=0.0) / t * (un[:, None] > t)
    prob[near] = np.minimum(np.interp(un, _RHO_U, _RHO, right=0.0) + np.trapezoid(inner, t, axis=1), 1.0)
    return prob


def pm1_miss(p, part, grid, runs):
    """Chance that the P-1 runs [(b1, b2)] on a part all miss a factor at each grid size. Larger bounds find a
    superset of what smaller ones find, so the best run decides (exact when the runs' bounds are nested)."""
    if not runs:
        return np.ones_like(grid)
    # A run with neither bound above another's finds nothing more.
    runs = {tuple(r) for r in runs}
    runs = [r for r in runs if not any(o != r and o[0] >= r[0] and o[1] >= r[1] for o in runs)]
    return 1.0 - np.max([pm1_find_prob(p, part, grid, b1, b2) for b1, b2 in runs], axis=0)


# ---- Model of log4(1 - phi/N) -----------------------------------------------------------------------------
# Unknown factors of each part form a Poisson process with intensity 1/d per decimal digit d (the GIMPS rule,
# ~1/b per bit level) above the TF depth, each missed by ECM with probability exp(-work / C(d)).
WORLDS = 4000
# Bins of the smallest unknown factor's size that sample_hidden stratifies by.
STRATA = 80
DMAX = 300.0
STEP = 0.01
# Confidence at which the smallest factor counts as known, or a bound on it as sure.
SURE = 0.999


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


def part_intensity(p, part, grid, work, pm1):
    """A part's unknown-factor intensity after its ECM work and P-1 runs. work: {part: ECM work};
    pm1: {part: [(b1, b2)]}."""
    return intensity(grid, work.get(part, 0.0)) * pm1_miss(p, part, grid, pm1.get(part, []))


def sample_hidden(rng, grid, lam):
    """(hidden, weight) per world: the sum of 10^-digits over a Poisson process with intensity lam on grid, and the
    world's probability. Worlds are stratified by the smallest point: none (one world), or in each of STRATA bins
    geometric in digits, WORLDS // STRATA worlds each, weighted by the exact chance the smallest falls there. A rare
    small factor, which moves log4 the most, so keeps its true weight however unlikely."""
    cum = np.concatenate([[0.0], np.cumsum(lam[:-1] * STEP)])
    mu = cum[-1] if cum.size else 0.0
    hidden, weight = [np.zeros(1)], [np.array([math.exp(-mu)])]
    if mu > 0:
        per = WORLDS // STRATA
        rows = np.arange(per)
        cum_edges = np.interp(np.geomspace(grid[0], grid[-1], STRATA + 1), grid, cum)
        for a, b in zip(cum_edges[:-1], cum_edges[1:]):
            prob = math.exp(-a) - math.exp(-b)
            if prob <= 0.0:
                continue
            # The smallest point, by the inverse CDF of 1 - e^-cum within [a, b); the rest are Poisson above it.
            first = a - np.log1p(rng.uniform(size=per) * np.expm1(a - b))
            n = rng.poisson(mu - first)
            rest = np.repeat(first, n) + rng.uniform(size=int(n.sum())) * np.repeat(mu - first, n)
            digits = np.interp(np.concatenate([first, rest]), cum, grid)
            hidden.append(np.bincount(np.concatenate([rows, np.repeat(rows, n)]), weights=10.0 ** -digits,
                                      minlength=per))
            weight.append(np.full(per, prob / per))
    return np.concatenate(hidden), np.concatenate(weight)


def weighted_mean_sd(y, weight):
    mean = float(weight @ y)
    return mean, math.sqrt(max(float(weight @ (y - mean) ** 2), 0.0))


def log4_with_hidden(log_prod, hidden, any_known):
    """log4(1 - phi/N) per world, given the known factors' log_prod and each world's hidden sum of 1/q."""
    # With no factor known or hidden below DMAX digits, 1 - phi/N is at most ~10^-DMAX.
    return log4_one_minus(log_prod - np.maximum(hidden, 0.0 if any_known else 10.0 ** -DMAX))


def unknown_intensity(p, tf, work, pm1):
    """(grid, lam): digit sizes above the shallowest TF depth and the intensity of unknown factors of N there, each
    part's counted above its own TF depth after its ECM work and P-1 runs."""
    grid = digit_grid(p, min(tf.values()))
    lam = sum(part_intensity(p, part, grid, work, pm1) * (grid >= tf[part] * math.log10(2)) for part in PARTS)
    return grid, lam


def smallest_unknown(p, q0, tf, work, pm1):
    """(chance that N has no unknown prime factor below q0, or None without q0; the bits b below which the chance of
    no unknown factor is at least SURE). The chance is e^-(expected unknown factors below)."""
    grid, lam = unknown_intensity(p, tf, work, pm1)
    if not grid.size:
        return (1.0 if q0 else None), p
    cum = np.cumsum(lam) * STEP
    prob = math.exp(-float(np.interp(math.log10(q0), grid, cum, left=0.0))) if q0 else None
    i = int(np.searchsorted(cum, -math.log(SURE), side="right"))
    sure_digits = grid[0] if i == 0 else (grid[i - 1] + STEP if i < grid.size else p * math.log10(2))
    return prob, sure_digits / math.log10(2)


def model(p, factors, tf, work, pm1):
    """(known, mean, sd) of log4(1 - phi/N): known from the listed factors alone; mean and sd over the model's
    unknown factors. factors: list of ints; tf: {part: TF depth in bits}; work: {part: ECM work};
    pm1: {part: [(b1, b2)]}."""
    log_prod = sum(math.log1p(-1 / q) for q in factors)
    known = float(log4_one_minus(log_prod)) if factors else None
    grid, lam = unknown_intensity(p, tf, work, pm1)
    hidden, weight = sample_hidden(np.random.default_rng(p), grid, lam)
    mean, sd = weighted_mean_sd(log4_with_hidden(log_prod, hidden, bool(factors)), weight)
    return known, mean, sd


# ---- Event logs ---------------------------------------------------------------------------------------------
# logs/<machine>/<YYYY-MM>.jsonl, append-only, one JSON event per line. Event kinds:
#   tf        {p, lo, hi, factors, by, at}            every candidate in [2^lo, 2^hi) tested; factors = primes found
#   factor    {p, q, by, at}                          a prime factor found by any means
#   ecm       {p, number, b1, b2, curves, by, at}     curves run on `number` (a key of NUMBERS)
#   pm1       {p, number, b1, b2, by, at}             one P-1 run on `number` (b2 = b1 when stage 2 was not run)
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
