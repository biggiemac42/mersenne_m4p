"""Drive mprime's P-1 and ECM over a list of jobs, one mprime instance with a worker per core.

  cpu_run.py prepare <run_dir> <cpu.csv> [--workers N] [--memory-mb M] [--high-mem-workers H]
  cpu_run.py run <run_dir> [--hours T]   start mprime; stop it once every worker's list is done, or after T hours
  cpu_run.py record <run_dir>    append newly finished runs to this machine's log as pm1, ecm and factor events

cpu.csv has the header kind,p,number,b1,b2,curves[,rate]: "pm1" rows give b1 and b2, "ecm" rows b1 and curves (mprime
picks B2); each worker runs its lines in descending rate, so a run stopped at a deadline leaves the lowest-rate
work. number is a key of m4p.NUMBERS (W = 2^p+1, LA = 2^(2p)+1, ...). Each line hands mprime the number's known
factors (3 and 5, and those this database lists for its parts), so a find is new; an ECM line ends at its first find.
mprime names save files by work type and n alone (m<n> for P-1, e<n> for ECM), whatever the bounds or the sign of c,
and the workers of one instance share a directory, so prepare refuses two lines of one kind on the same n: they
would load each other's save files. Jobs are spread over the workers by predicted time. mprime keeps its save files,
so `run` can be stopped (SIGTERM) and restarted. mprime is found in $M4P_MPRIME (default ~/factor-stuff/mprime/mprime).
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
import steps

MPRIME = os.path.expanduser(os.environ.get("M4P_MPRIME", "~/factor-stuff/mprime/mprime"))
POLL_SECONDS = 30
KINDS = ("pm1", "ecm")


def known_factors(p, number, ex):
    """Factors mprime should divide out of the number: its small non-N factors and every listed one of its parts."""
    small = list(m4p.NUMBER_FORMS[number][2])
    parts = m4p.NUMBERS[number]
    return small + sorted(q for q in ex.get(p, {"factors": ()})["factors"] if m4p.part_of(p, q) in parts)


def read_jobs(jobs_csv):
    """[(kind, p, number, b1, b2 or curves, rate)] from cpu.csv, checked; rate is 0 when the file has none."""
    jobs, seen = [], set()
    with open(jobs_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            kind, p, number, b1 = r["kind"], int(r["p"]), r["number"], int(float(r["b1"]))
            if kind not in KINDS or number not in m4p.NUMBERS:
                raise SystemExit(f"unsupported job {r}")
            if kind == "pm1":
                arg = int(float(r["b2"]))
                ok = steps.PM1_MIN_B1 <= b1 <= arg
            else:
                arg = int(r["curves"])
                ok = b1 >= steps.ECM_MIN_B1 and arg >= 1
            if not ok:
                raise SystemExit(f"unsupported bounds {r}")
            key = (kind, m4p.NUMBER_FORMS[number][0] * p)
            if key in seen:
                raise SystemExit(f"two {kind} lines on 2^{key[1]}±1 would share save files: {r}")
            seen.add(key)
            jobs.append((kind, p, number, b1, arg, float(r.get("rate") or 0.0)))
    return jobs


def job_hours(job):
    kind, p, number, b1, arg, _ = job
    return steps.pm1_hours(p, number, b1, arg) if kind == "pm1" else arg * steps.ecm_hours(p, number, b1)


def prepare(run_dir, jobs_csv, workers, memory_mb, high_mem_workers):
    if os.path.exists(os.path.join(run_dir, "worktodo.txt")):
        raise SystemExit(f"{run_dir} already has a worktodo.txt; use a new directory")
    jobs = read_jobs(jobs_csv)
    ex = build.load_imports()
    build.apply_events(ex)
    # Longest first onto the least-loaded worker; each worker then runs its lines by descending rate.
    load, lines = [0.0] * workers, [[] for _ in range(workers)]
    for job in sorted(jobs, key=lambda j: -job_hours(j)):
        kind, p, number, b1, arg, rate = job
        w = load.index(min(load))
        load[w] += job_hours(job)
        mult, c, _ = m4p.NUMBER_FORMS[number]
        factors = ",".join(str(q) for q in known_factors(p, number, ex))
        # ECM's B2 of 0 lets mprime pick it.
        line = f"Pminus1=1,2,{mult * p},{c},{b1},{arg}" if kind == "pm1" else f"ECM2=1,2,{mult * p},{c},{b1},0,{arg}"
        lines[w].append((rate, f'{line},"{factors}"\n' if factors else f"{line}\n"))
    lines = [[text for _, text in sorted(ls, key=lambda r: -r[0])] for ls in lines]
    os.makedirs(run_dir, exist_ok=True)
    # Pminus1BestB2=0 keeps the jobs' B2 instead of mprime's own choice.
    settings = ["UsePrimenet=0", "StressTester=0", f"NumWorkers={workers}", "CoresPerTest=1", "WorkPreference=0",
                f"Memory={min(workers, high_mem_workers) * memory_mb}", f"MaxHighMemWorkers={high_mem_workers}",
                "Pminus1BestB2=0", "ContinueECM=0"]
    with open(os.path.join(run_dir, "prime.txt"), "w") as fh:
        fh.write("\n".join(settings) + "\n")
        for w in range(workers):
            # hwloc numbering interleaves hyperthread siblings, so even PUs are distinct physical cores.
            fh.write(f"\n[Worker #{w + 1}]\nAffinity={2 * w}\nMemory={memory_mb}\n")
    with open(os.path.join(run_dir, "worktodo.txt"), "w") as fh:
        for w in range(workers):
            fh.write(f"[Worker #{w + 1}]\n")
            fh.writelines(lines[w])
    counts = {kind: sum(1 for j in jobs if j[0] == kind) for kind in KINDS}
    print(f"{run_dir}: {counts['pm1']} P-1 and {counts['ecm']} ECM lines on {workers} workers, "
          f"{max(load):.2f} h predicted for the busiest")


def pending(run_dir):
    # mprime rewrites the ECM2= lines it has read as ECM=.
    with open(os.path.join(run_dir, "worktodo.txt")) as fh:
        return sum(1 for line in fh if line.lower().startswith(("pminus1=", "ecm2=", "ecm=")))


def run(run_dir, hours):
    deadline = time.time() + hours * 3600 if hours else None
    with open(os.path.join(run_dir, "screen.log"), "a") as log:
        child = subprocess.Popen([MPRIME, "-d", f"-W{os.path.abspath(run_dir)}"], cwd=run_dir, stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    stopping = False

    def on_term(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    with open(os.path.join(run_dir, "cpu_run.pid"), "w") as fh:
        fh.write(f"{os.getpid()}\n")
    while not stopping and child.poll() is None and pending(run_dir):
        if deadline and time.time() >= deadline:
            stopping = True
            break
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
    """Log each newly finished P-1 run and ECM line once; run_dir/recorded.json holds how many results were logged."""
    marker = os.path.join(run_dir, "recorded.json")
    done = 0
    if os.path.exists(marker):
        with open(marker) as fh:
            done = json.load(fh)["results"]
    rs = results(run_dir)
    events, found, runs = [], [], {"P-1": 0, "ECM": 0}
    for r in rs[done:]:
        kind = r.get("worktype")
        if kind not in runs or r.get("k") != 1 or r.get("b") != 2:
            continue
        p, number = m4p.number_of(r["n"], r["c"])
        prog = r["program"]
        by = f"mprime {prog['version']} {kind}"
        at = r["timestamp"].replace(" ", "T") + "Z"
        if kind == "P-1":
            events.append({"ev": "pm1", "p": p, "number": number, "b1": r["b1"], "b2": r.get("b2", r["b1"]),
                           "by": by, "at": at})
        else:
            # On a find, "b2" is the finding curve's stage-2 point; "average-b2" covers the whole line.
            events.append({"ev": "ecm", "p": p, "number": number, "b1": r["b1"], "b2": r.get("average-b2", r["b2"]),
                           "curves": r["curves"], "by": by, "at": at})
        runs[kind] += 1
        for q in m4p.prime_factors(p, r.get("factors", [])):
            events.append({"ev": "factor", "p": p, "q": str(q), "by": by, "at": at})
            found.append(f"p={p} {number} {kind}: {q} ({m4p.part_of(p, q)})")
    m4p.append_events(events)
    with open(marker + ".tmp", "w") as fh:
        json.dump({"results": len(rs)}, fh)
    os.replace(marker + ".tmp", marker)
    print(f"{runs['P-1']} P-1 runs, {runs['ECM']} ECM lines and {len(found)} factors logged")
    for line in found:
        print(f"  {line}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("run_dir")
    pr.add_argument("jobs_csv")
    pr.add_argument("--workers", type=int, default=steps.CORES)
    pr.add_argument("--memory-mb", type=int, default=steps.PM1_MEMORY_MB)
    pr.add_argument("--high-mem-workers", type=int, default=steps.PM1_HIGH_MEM_WORKERS)
    ru = sub.add_parser("run")
    ru.add_argument("run_dir")
    ru.add_argument("--hours", type=float)
    sub.add_parser("record").add_argument("run_dir")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.run_dir, a.jobs_csv, a.workers, a.memory_mb, a.high_mem_workers)
    elif a.cmd == "run":
        run(a.run_dir, a.hours)
    else:
        record(a.run_dir)


if __name__ == "__main__":
    main()
