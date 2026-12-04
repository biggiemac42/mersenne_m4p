"""Drive mprime's P-1 over a list of (p, number, B1, B2) jobs, one mprime instance with a worker per core.

  pm1_run.py prepare <run_dir> <jobs.csv> [--workers N] [--memory-mb M]   jobs.csv rows: p,number,b1,b2
  pm1_run.py run <run_dir>       start mprime and stop it once every worker's list is done
  pm1_run.py record <run_dir>    append newly finished runs to this machine's log as pm1 and factor events

number is a key of m4p.NUMBERS (W = 2^p+1, LA = 2^(2p)+1, ...). Each line hands mprime the number's known factors
(3 and 5, and those this database lists for its parts), so a find is new. Jobs are spread over the workers by
predicted time. mprime keeps its own save files, so `run` can be stopped (SIGTERM) and restarted. mprime is found in
$M4P_MPRIME (default ~/factor-stuff/mprime/mprime).
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import time

import build
import m4p
import next_work

MPRIME = os.path.expanduser(os.environ.get("M4P_MPRIME", "~/factor-stuff/mprime/mprime"))
POLL_SECONDS = 30


def known_factors(p, number, ex):
    """Factors mprime should divide out of the number: its small non-N factors and every listed one of its parts."""
    small = list(m4p.NUMBER_FORMS[number][2])
    parts = m4p.NUMBERS[number]
    return small + sorted(q for q in ex.get(p, {"factors": ()})["factors"] if m4p.part_of(p, q) in parts)


def prepare(run_dir, jobs_csv, workers, memory_mb):
    if os.path.exists(os.path.join(run_dir, "worktodo.txt")):
        raise SystemExit(f"{run_dir} already has a worktodo.txt; use a new directory")
    with open(jobs_csv, newline="") as fh:
        jobs = [(int(r[0]), r[1], int(float(r[2])), int(float(r[3]))) for r in csv.reader(fh)
                if r and r[0].strip().isdigit()]
    for p, number, b1, b2 in jobs:
        if number not in m4p.NUMBERS or not next_work.PM1_MIN_B1 <= b1 <= b2:
            raise SystemExit(f"unsupported job {(p, number, b1, b2)}")
    ex = build.load_imports()
    build.apply_events(ex)
    # Longest first onto the least-loaded worker.
    load, lines = [0.0] * workers, [[] for _ in range(workers)]
    for p, number, b1, b2 in sorted(jobs, key=lambda j: -next_work.pm1_hours(j[0], j[1], j[2], j[3])):
        w = load.index(min(load))
        load[w] += next_work.pm1_hours(p, number, b1, b2)
        mult, c, _ = m4p.NUMBER_FORMS[number]
        factors = ",".join(str(q) for q in known_factors(p, number, ex))
        lines[w].append(f'Pminus1=1,2,{mult * p},{c},{b1},{b2},"{factors}"\n' if factors
                        else f"Pminus1=1,2,{mult * p},{c},{b1},{b2}\n")
    os.makedirs(run_dir, exist_ok=True)
    # Pminus1BestB2=0 keeps the jobs' B2 instead of mprime's own choice.
    settings = ["UsePrimenet=0", "StressTester=0", f"NumWorkers={workers}", "CoresPerTest=1", "WorkPreference=0",
                f"Memory={workers * memory_mb}", f"MaxHighMemWorkers={workers}", "Pminus1BestB2=0"]
    with open(os.path.join(run_dir, "prime.txt"), "w") as fh:
        fh.write("\n".join(settings) + "\n")
        for w in range(workers):
            # hwloc numbering interleaves hyperthread siblings, so even PUs are distinct physical cores.
            fh.write(f"\n[Worker #{w + 1}]\nAffinity={2 * w}\nMemory={memory_mb}\n")
    with open(os.path.join(run_dir, "worktodo.txt"), "w") as fh:
        for w in range(workers):
            fh.write(f"[Worker #{w + 1}]\n")
            fh.writelines(lines[w])
    print(f"{run_dir}: {len(jobs)} jobs on {workers} workers, {max(load):.2f} h predicted for the busiest")


def pending(run_dir):
    with open(os.path.join(run_dir, "worktodo.txt")) as fh:
        return sum(1 for line in fh if line.lower().startswith("pminus1="))


def run(run_dir):
    with open(os.path.join(run_dir, "screen.log"), "a") as log:
        child = subprocess.Popen([MPRIME, "-d", f"-W{os.path.abspath(run_dir)}"], cwd=run_dir, stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    stopping = False

    def on_term(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    with open(os.path.join(run_dir, "pm1_run.pid"), "w") as fh:
        fh.write(f"{os.getpid()}\n")
    while not stopping and child.poll() is None and pending(run_dir):
        time.sleep(POLL_SECONDS)
    if child.poll() is None:
        child.send_signal(signal.SIGTERM)  # mprime writes its save files and exits
        child.wait()
    left = pending(run_dir)
    print(f"{'stopped' if stopping or left else 'finished'}; {left} jobs left (mprime exit {child.returncode})")


def results(run_dir):
    path = os.path.join(run_dir, "results.json.txt")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip("\0\n ")]


def record(run_dir):
    """Log each newly finished P-1 run once; run_dir/recorded.json holds how many results were logged."""
    marker = os.path.join(run_dir, "recorded.json")
    done = 0
    if os.path.exists(marker):
        with open(marker) as fh:
            done = json.load(fh)["results"]
    rs = results(run_dir)
    events, found = [], []
    for r in rs[done:]:
        if r.get("worktype") != "P-1" or r.get("k") != 1 or r.get("b") != 2:
            continue
        p, number = m4p.number_of(r["n"], r["c"])
        prog = r["program"]
        by = f"mprime {prog['version']} P-1"
        at = r["timestamp"].replace(" ", "T") + "Z"
        events.append({"ev": "pm1", "p": p, "number": number, "b1": r["b1"], "b2": r.get("b2", r["b1"]), "by": by,
                       "at": at})
        for q in m4p.prime_factors(p, r.get("factors", [])):
            events.append({"ev": "factor", "p": p, "q": str(q), "by": by, "at": at})
            found.append(f"p={p} {number}: {q} ({m4p.part_of(p, q)})")
    m4p.append_events(events)
    with open(marker + ".tmp", "w") as fh:
        json.dump({"results": len(rs)}, fh)
    os.replace(marker + ".tmp", marker)
    print(f"{len(events) - len(found)} P-1 runs and {len(found)} factors logged")
    for line in found:
        print(f"  {line}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("run_dir")
    pr.add_argument("jobs_csv")
    pr.add_argument("--workers", type=int, default=16)
    pr.add_argument("--memory-mb", type=int, default=1000)
    for name in ("run", "record"):
        sub.add_parser(name).add_argument("run_dir")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.run_dir, a.jobs_csv, a.workers, a.memory_mb)
    else:
        {"run": run, "record": record}[a.cmd](a.run_dir)


if __name__ == "__main__":
    main()
