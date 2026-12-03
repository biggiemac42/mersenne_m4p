"""Import factors of N from factordb.com as factor events.

  factordb_import.py [--p-min P] [--p-max P] [--factorless]

Looks up factordb's known factorization of 2^(4p)-1 (or of 2^p-1, 2^p+1 and 2^(2p)+1 where factordb has not stored
2^(4p)-1) for every prime p in the range (lookups only: no number is created), and logs each prime factor this database lacks that lies below the listed-factor bound
2^(ceil(log2(p*q0)) + 20). Factors already known are skipped, so a rerun adds only what factordb has learned since;
factors are logged as they arrive, so the run can be stopped at any time. A factor factordb knows below the recorded
TF depth is reported, since the TF should have found it. Rebuild data/ afterwards.
"""
import argparse
import json
import math

import sympy

import build
import factordb
import m4p

PROGRESS_EVERY = 500


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p-min", type=int, default=3)
    ap.add_argument("--p-max", type=int)
    ap.add_argument("--factorless", action="store_true",
                    help="only exponents with no known factor, where factordb's deeper factors are within the bound")
    a = ap.parse_args()
    with open(f"{m4p.REPO}/config.json") as fh:
        p_max = a.p_max or json.load(fh)["p_max"]
    ex = build.load_imports()
    build.apply_events(ex)
    exponents = [p for p in sympy.primerange(a.p_min, p_max + 1)
                 if not (a.factorless and ex.get(p, {}).get("factors"))]
    print(f"{len(exponents)} exponents to look up", flush=True)
    client = factordb.Client()
    logged, below_tf, notes = 0, [], []
    try:
        for n, (p, primes, previews, errors, _) in enumerate(client.known_primes(exponents), 1):
            e = ex.setdefault(p, {"factors": set(), "tf": None})
            notes += [f"p={p}: {err}" for err in errors]
            known = e["factors"] | primes
            limit = 2 ** m4p.cutoff_bits(p, min(known)) if known else 0
            events = []
            for q in sorted(primes - e["factors"]):
                if q >= limit:
                    continue
                try:
                    part = m4p.check_factor(p, q)
                except ValueError as err:
                    notes.append(f"rejected: {err}")
                    continue
                e["factors"].add(q)
                events.append({"ev": "factor", "p": p, "q": str(q), "by": "factordb", "at": m4p.utc_now()})
                if q < 2 ** m4p.tf_depth(p, e["tf"]):
                    below_tf.append(f"p={p} {part} {q} ({math.log2(q):.1f} bits, TF depth {e['tf']})")
            m4p.append_events(events)
            logged += len(events)
            for digits in previews:
                if not known or (digits - 1) / math.log10(2) < m4p.cutoff_bits(p, min(known)):
                    notes.append(f"p={p}: a {digits}-digit prime within the bound was not sent in full; add it by hand")
            if n % PROGRESS_EVERY == 0:
                print(f"p={p}: {logged} new factors logged; factordb usage {dict(client.used)}", flush=True)
    except factordb.Refused as err:
        notes.append(f"stopped by factordb's limits; rerun with --p-min {err.resume}")
    print(f"{logged} new factors from factordb logged")
    for line in below_tf:
        print(f"  below the recorded TF depth: {line}")
    for line in notes:
        print(f"  {line}")


if __name__ == "__main__":
    main()
