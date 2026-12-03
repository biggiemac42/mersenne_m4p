"""Drive the M4P build of mfaktc over a list of (p, bit_min, bit_max) jobs.

mfaktc's GPU sieve only works when its largest sieve prime is below the exponent, and it fails (CUDA "invalid
configuration") when the k range is smaller than its class count, so jobs are grouped into one directory per
GPUSievePrimes band, plus band_0 for small-k jobs, which Python checks candidate by candidate (mfaktc's CPU sieve
costs seconds per job however small). Each mfaktc directory has its own mfaktc.ini and a queue.txt fed into
worktodo.txt in chunks. mfaktc deletes finished lines from worktodo.txt and checkpoints every class, so `run` can be
stopped (SIGTERM) and restarted at any time.

  tf_run.py prepare <run_dir> <jobs.csv>     jobs.csv rows: p,bit_min,bit_max (header optional)
  tf_run.py run <run_dir>                    run every band until its queue is empty
  tf_run.py reroute <run_dir>                re-sort every pending job into the band it now belongs to
  tf_run.py record <run_dir>                 append newly finished ranges to this machine's log as tf events
  tf_run.py collect <run_dir> <out.csv>      one row per finished range, factors split into primes

mfaktc is the M4P build (tools/mfaktc-m4p.patch), found in $M4P_MFAKTC (default ~/factor-stuff/mfaktc-m4p) next to
the mfaktc.ini used as the template.
"""
import csv
import datetime
import glob
import json
import os
import re
import signal
import subprocess
import sys

import sympy

import m4p

MFAKTC_DIR = os.path.expanduser(os.environ.get("M4P_MFAKTC", "~/factor-stuff/mfaktc-m4p"))

# (smallest exponent, GPUSievePrimes): mfaktc rounds the count, and its largest sieve prime must stay below p.
SIEVE_BANDS = [(350438, 30000), (285560, 25000), (172032, 15000), (96224, 9000), (47712, 5000),
               (15818, 2000), (8664, 1000), (2054, 500), (252, 100)]
MIN_EXPONENT = 1000
# Jobs whose k_max = 2^bit_max / 2p is below this are checked exactly in Python; the GPU sieve fails below ~2^12.
EXACT_MAX_K = 2 ** 14
EXACT_BAND = 0
WORKTODO_CHUNK = 200


def band_of(p, bit_max):
    if 2 ** bit_max // (2 * p) < EXACT_MAX_K:
        return EXACT_BAND
    return next(n for lo, n in SIEVE_BANDS if p >= lo)


def band_dirs(run_dir):
    return sorted((os.path.join(run_dir, d) for d in os.listdir(run_dir) if d.startswith("band_")),
                  key=lambda d: -int(d.rsplit("_", 1)[1]))


def ini_text(sieve_primes):
    with open(os.path.join(MFAKTC_DIR, "mfaktc.ini")) as fh:
        text = fh.read()
    settings = [("StopAfterFactor", 0), ("LegacyResultsTxt", 1), ("Stages", 0), ("TimeStampInResults", 1),
                ("SieveOnGPU", 1), ("GPUSievePrimes", sieve_primes)]
    for key, value in settings:
        text, n = re.subn(rf"(?m)^{key}=.*$", f"{key}={value}", text)
        if n != 1:
            raise SystemExit(f"mfaktc.ini: expected one {key}= line, found {n}")
    return text


def parse_job(line):
    p, lo, hi = (int(c) for c in line.strip().split("=", 1)[1].split(",")[:3])
    return p, lo, hi


def enqueue(run_dir, jobs):
    for p, lo, hi in jobs:
        if p < MIN_EXPONENT or not 0 < lo < hi <= 95:
            raise SystemExit(f"unsupported job {(p, lo, hi)}")
    by_band = {}
    for job in jobs:
        by_band.setdefault(band_of(job[0], job[2]), []).append(job)
    for band, band_jobs in sorted(by_band.items()):
        d = os.path.join(run_dir, f"band_{band}")
        os.makedirs(d, exist_ok=True)
        if band != EXACT_BAND:
            with open(os.path.join(d, "mfaktc.ini"), "w") as fh:
                fh.write(ini_text(band))
        with open(os.path.join(d, "queue.txt"), "a") as fh:
            fh.writelines(f"Factor={p},{lo},{hi}\n" for p, lo, hi in band_jobs)
        print(f"{d}: {len(band_jobs)} jobs queued")


def prepare(run_dir, jobs_csv):
    with open(jobs_csv, newline="") as fh:
        enqueue(run_dir, [tuple(int(c) for c in row[:3]) for row in csv.reader(fh)
                          if row and row[0].strip().isdigit()])


def reroute(run_dir):
    jobs = []
    for d in band_dirs(run_dir):
        for name in ("worktodo.txt", "queue.txt"):
            jobs += [parse_job(line) for line in job_lines(os.path.join(d, name))]
            open(os.path.join(d, name), "w").close()
        for ckp in glob.glob(os.path.join(d, "*.ckp")) + glob.glob(os.path.join(d, "*.ckp.bu")):
            os.remove(ckp)
    enqueue(run_dir, jobs)


def job_lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [line for line in fh if line.strip().lower().startswith("factor=")]


def refill(d):
    """Move the next chunk of queue.txt into an empty worktodo.txt; mfaktc rewrites worktodo after every line."""
    worktodo, queue = os.path.join(d, "worktodo.txt"), os.path.join(d, "queue.txt")
    if job_lines(worktodo):
        return
    lines = job_lines(queue)
    with open(worktodo, "w") as fh:
        fh.writelines(lines[:WORKTODO_CHUNK])
    tmp = queue + ".tmp"
    with open(tmp, "w") as fh:
        fh.writelines(lines[WORKTODO_CHUNK:])
    os.replace(tmp, queue)


def pending(d):
    return len(job_lines(os.path.join(d, "worktodo.txt"))) + len(job_lines(os.path.join(d, "queue.txt")))


def run_exact(d):
    """Test every candidate f = 2kp+1 in each job's range with 2^(4p) mod f; record the prime ones that divide."""
    path = os.path.join(d, "results.json.txt")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {(r["exponent"], r["bitlo"], r["bithi"]) for r in map(json.loads, fh) if r["rangecomplete"]}
    jobs = [parse_job(line) for name in ("worktodo.txt", "queue.txt") for line in job_lines(os.path.join(d, name))]
    with open(path, "a") as out:
        for p, lo, hi in jobs:
            if (p, lo, hi) in done:
                continue
            k_lo = max(1, -(-(2 ** lo - 1) // (2 * p)))
            k_hi = (2 ** hi - 2) // (2 * p)
            found = [f for f in (2 * k * p + 1 for k in range(k_lo, k_hi + 1))
                     if pow(2, 4 * p, f) == 1 and sympy.isprime(f)]
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            rec = {"exponent": p, "worktype": "TF", "status": "F" if found else "NF", "bitlo": lo, "bithi": hi,
                   "rangecomplete": True, "program": {"name": "tf_run.py exact"}, "timestamp": stamp}
            if found:
                rec["factors"] = [str(f) for f in found]
            out.write(json.dumps(rec) + "\n")
            out.flush()
    for name in ("worktodo.txt", "queue.txt"):
        open(os.path.join(d, name), "w").close()


def run(run_dir):
    child = None
    stopping = False

    def on_term(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)  # mfaktc finishes the current class, checkpoints and exits

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    with open(os.path.join(run_dir, "tf_run.pid"), "w") as fh:
        fh.write(f"{os.getpid()}\n")
    for d in band_dirs(run_dir):
        if d.endswith(f"band_{EXACT_BAND}"):
            if not stopping:
                run_exact(d)
            continue
        while pending(d) and not stopping:
            refill(d)
            before = pending(d)
            with open(os.path.join(d, "screen.log"), "a") as log:
                child = subprocess.Popen([os.path.join(MFAKTC_DIR, "mfaktc")], cwd=d, stdout=log,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                rc = child.wait()
            if not stopping and (rc != 0 or pending(d) == before):
                raise SystemExit(f"{d}: mfaktc exited {rc} with {pending(d)} lines left; see screen.log")
        if stopping:
            break
    left = sum(pending(d) for d in band_dirs(run_dir))
    print(f"{'stopped' if stopping else 'finished'}; {left} jobs left", flush=True)


def prime_factors(p, reported):
    """Primes of N (other than 3 and 5) in mfaktc's reported factors, which can be products of factors of
    different parts."""
    primes = set()
    for f in reported:
        q = int(f)
        if pow(2, 4 * p, q) != 1:
            raise SystemExit(f"p={p}: reported factor {q} does not divide 2^(4p)-1")
        primes.update(r for r in sympy.factorint(q) if r not in (3, 5))
    return sorted(primes)


def results(d):
    path = os.path.join(d, "results.json.txt")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def record(run_dir):
    """Log each newly finished complete range once; run_dir/recorded.json holds how many results were logged."""
    marker = os.path.join(run_dir, "recorded.json")
    done = {}
    if os.path.exists(marker):
        with open(marker) as fh:
            done = json.load(fh)
    events, partial = [], []
    for d in band_dirs(run_dir):
        rs = results(d)
        for r in rs[done.get(os.path.basename(d), 0):]:
            prog = r["program"]
            by = f"mfaktc {prog['version']} M4P" if prog["name"] == "mfaktc" else prog["name"]
            p, at = r["exponent"], r["timestamp"].replace(" ", "T") + "Z"
            primes = [str(q) for q in prime_factors(p, r.get("factors", []))]
            if r["rangecomplete"]:
                events.append({"ev": "tf", "p": p, "lo": r["bitlo"], "hi": r["bithi"], "factors": primes,
                               "by": by, "at": at})
            else:
                # mfaktc stops a range after 20 reported factors (composites count), but each one is still found.
                events += [{"ev": "factor", "p": p, "q": q, "by": by, "at": at} for q in primes]
                partial.append(f"{p},{r['bitlo']},{r['bithi']}")
        done[os.path.basename(d)] = len(rs)
    m4p.append_events(events)
    with open(marker + ".tmp", "w") as fh:
        json.dump(done, fh)
    os.replace(marker + ".tmp", marker)
    print(f"{len(events)} events logged")
    if partial:
        print("Ranges mfaktc left incomplete (factors logged, depth not); rerun them in narrower bit levels:")
        for job in partial:
            print(f"  {job}")


def collect(run_dir, out_csv):
    rows = []
    for d in band_dirs(run_dir):
        for r in results(d):
            p = r["exponent"]
            found = ";".join(f"{q}:{m4p.part_of(p, q)}" for q in prime_factors(p, r.get("factors", [])))
            rows.append((p, r["bitlo"], r["bithi"], r["rangecomplete"], found, r["timestamp"]))
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["p", "bitlo", "bithi", "complete", "prime_factors", "timestamp"])
        w.writerows(sorted(rows))
    print(f"{len(rows)} results -> {out_csv}")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"prepare": prepare, "run": run, "reroute": reroute, "record": record, "collect": collect}[cmd](*args)
