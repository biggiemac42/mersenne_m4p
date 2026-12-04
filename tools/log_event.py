"""Append a factor, ECM or P-1 result to this machine's log (logs/<machine>/<YYYY-MM>.jsonl).

  log_event.py factor <p> <q> [--by TEXT]
  log_event.py curves <p> <number> <B1> <B2> <curves> [--by TEXT]     number: M, W, LA, MW or ALL
  log_event.py pm1 <p> <number> <B1> <B2> [--by TEXT]                  B2 = B1 when stage 2 was not run

A factor is checked to be a prime factor of N before it is logged. Rebuild data/ with tools/build.py afterwards.
"""
import argparse

import m4p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    f = sub.add_parser("factor")
    f.add_argument("p", type=int)
    f.add_argument("q", type=int)
    f.add_argument("--by", default="unspecified")
    c = sub.add_parser("curves")
    c.add_argument("p", type=int)
    c.add_argument("number", choices=sorted(m4p.NUMBERS))
    c.add_argument("b1", type=float)
    c.add_argument("b2", type=float)
    c.add_argument("curves", type=int)
    c.add_argument("--by", default="unspecified")
    m = sub.add_parser("pm1")
    m.add_argument("p", type=int)
    m.add_argument("number", choices=sorted(m4p.NUMBERS))
    m.add_argument("b1", type=float)
    m.add_argument("b2", type=float)
    m.add_argument("--by", default="unspecified")
    a = ap.parse_args()
    if a.kind == "factor":
        part = m4p.check_factor(a.p, a.q)
        ev = {"ev": "factor", "p": a.p, "q": str(a.q), "by": a.by, "at": m4p.utc_now()}
        print(f"p={a.p}: {a.q} is a prime factor of part {part}")
    elif a.kind == "curves":
        if a.curves <= 0 or a.b2 < a.b1:
            raise SystemExit("need curves > 0 and B2 >= B1")
        ev = {"ev": "ecm", "p": a.p, "number": a.number, "b1": int(a.b1), "b2": int(a.b2), "curves": a.curves,
              "by": a.by, "at": m4p.utc_now()}
    else:
        if a.b2 < a.b1:
            raise SystemExit("need B2 >= B1")
        ev = {"ev": "pm1", "p": a.p, "number": a.number, "b1": int(a.b1), "b2": int(a.b2), "by": a.by,
              "at": m4p.utc_now()}
    m4p.append_events([ev])
    print(f"logged to logs/{m4p.machine_name()}/{ev['at'][:7]}.jsonl")


if __name__ == "__main__":
    main()
