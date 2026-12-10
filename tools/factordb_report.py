"""Report to factordb.com, anonymously, the factors this database knows that factordb lacks.

  factordb_report.py [--p-min P] [--p-max P] [--dry-run] [--create | --unsynced] [--quota-share F]

For every exponent with a known factor, looks up factordb's factorization of 2^(4p)-1 and submits the prime factors
it does not list (all known factors, not only the listed ones) with report_factors; factordb checks each one
exactly. Where factordb has not stored 2^(4p)-1, each factor goes to the stored divisor holding its part (2^p-1,
2^p+1 or 2^(2p)+1), and a factor whose part has no stored number is counted instead. --dry-run prints what would be
sent.

The ledger factordb/<machine>.jsonl accounts for our own finds (factors whose first log event is not a factordb
import) that factordb holds: those a lookup listed and those a report delivered. --unsynced looks up only the
exponents with an own find that neither the ledger nor a factordb import accounts for, so a sync after new finds
costs one lookup per exponent that gained a factor. Factors that came only from import/ are taken to be in factordb.

--create covers every prime in the range, factors known or not, and first stores 2^(4p)-1 wherever factordb lacks
it (7 new numbers each: it, L, A and the pieces between them), then sends every missing factor to it. New numbers
count against factordb's limit of 5000 per 30 minutes; factors reported to stored numbers do not.

Missing factors of M = 2^p-1 are listed at the end with the program that found them: factordb imports
mersenne.ca's Mersenne factors, so these are probably new to GIMPS as well and worth reporting at mersenne.org.
"""
import argparse
import collections
import json

import sympy

import build
import factordb
import m4p

PROGRESS_EVERY = 500


def finders():
    """({(p, q): the `by` of the first log event that recorded q}, {p: own finds}): factors only in import/ are absent
    from both, and an own find is one no factordb import ever listed."""
    by, imported = {}, set()
    for ev in m4p.read_events():
        if ev["ev"] == "factor":
            found = [ev["q"]]
        elif ev["ev"] == "tf":
            found = ev["factors"]
        else:
            continue
        for q in found:
            by.setdefault((ev["p"], int(q)), ev["by"])
            if ev["by"] == "factordb":
                imported.add((ev["p"], int(q)))
    own = collections.defaultdict(set)
    for (p, q) in by.keys() - imported:
        own[p].add(q)
    return by, own


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p-min", type=int, default=3)
    ap.add_argument("--p-max", type=int)
    ap.add_argument("--dry-run", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--create", action="store_true", help="store 2^(4p)-1 where factordb lacks it")
    mode.add_argument("--unsynced", action="store_true", help="only exponents with own finds the ledger lacks")
    ap.add_argument("--quota-share", type=float, default=factordb.QUOTA_SHARE,
                    help="share of each factordb budget to use per 30-minute window")
    a = ap.parse_args()
    with open(f"{m4p.REPO}/config.json") as fh:
        p_max = a.p_max or json.load(fh)["p_max"]
    ex = build.load_imports()
    build.apply_events(ex)
    found_by, own = finders()
    held = factordb.read_ledger()
    if a.create:
        exponents = list(sympy.primerange(max(a.p_min, 3), p_max + 1))
    elif a.unsynced:
        exponents = sorted(p for p, qs in own.items() if qs - held[p] and a.p_min <= p <= p_max)
    else:
        exponents = sorted(p for p, e in ex.items() if e["factors"] and a.p_min <= p <= p_max)
    print(f"{len(exponents)} exponents to look up", flush=True)
    client = factordb.Client(a.quota_share)
    creates, reports, notes, mersenne, listed = [], [], [], [], []
    counts = collections.Counter()
    unstored = collections.Counter()

    def send():
        """Store the queued numbers, then report the queued factors (some of them to those numbers)."""
        for method, queue in (("get_id", creates), ("report_factors", reports)):
            if not queue:
                continue
            try:
                results = client.batch([(method, params) for _, params in queue])
            except factordb.Refused:
                raise factordb.Refused(min(p for p, _ in creates + reports))
            delivered = []
            for (p, params), r in zip(queue, results):
                if "error" in r:
                    notes.append(f"p={p}: {method} {r['error']}")
                elif method == "get_id":
                    counts["created"] += 1
                else:
                    counts["sent"] += len(params["factors"])
                    delivered.append((p, {int(q) for q in params["factors"]} & own[p]))
            factordb.append_ledger(delivered, "reported")
            queue.clear()
        factordb.append_ledger(listed, "listed")
        listed.clear()

    try:
        for n, (p, primes, previews, errors, targets) in enumerate(client.known_primes(exponents), 1):
            if n % PROGRESS_EVERY == 0:
                print(f"p={p}: {dict(counts)}; factordb usage {dict(client.used)}", flush=True)
            notes += [f"p={p}: lookup {err}" for err in errors]
            if not a.dry_run:
                listed.append((p, (own[p] & primes) - held[p]))
            whole = {"expr": f"2^{4 * p}-1"}
            if a.create and targets["M"] != whole:
                if a.dry_run:
                    counts["created"] += 1
                else:
                    creates.append((p, {"expr": whole["expr"], "create": True}))
                targets = dict.fromkeys(m4p.PARTS, whole)
            # A prime factordb sent only as a preview cannot be compared; leave factors of that size alone.
            missing = sorted(q for q in ex.get(p, {"factors": set()})["factors"] - primes
                             if len(str(q)) not in previews)
            by_target = {}
            for q in missing:
                part = m4p.part_of(p, q)
                if targets[part] is None:
                    unstored[part] += 1
                    continue
                if part == "M":
                    mersenne.append((p, q))
                by_target.setdefault(targets[part]["expr"], []).append(q)
            for expr, qs in by_target.items():
                if a.dry_run:
                    print(f"p={p} -> {expr}: " + " ".join(f"{q}({m4p.part_of(p, q)})" for q in qs))
                    counts["sent"] += len(qs)
                    continue
                reports.append((p, {"target": {"expr": expr}, "factors": [str(q) for q in qs], "credit": False}))
            if len(creates) >= factordb.BATCH or len(reports) >= factordb.BATCH or len(listed) >= PROGRESS_EVERY:
                send()
        send()
    except factordb.Refused as err:
        notes.append(f"stopped by factordb's limits; rerun with --p-min {err.resume}")
    verb = "would be" if a.dry_run else "were"
    print(f"{counts['sent']} missing factors {verb} sent; {counts['created']} numbers {verb} created")
    if unstored:
        print(f"Not sent, as factordb stores no number holding their part: {dict(unstored)}")
    for line in notes:
        print(f"  {line}")
    if mersenne:
        print("Factors of 2^p-1 that factordb lacked, so probably new to GIMPS (report at mersenne.org):")
        for p, q in mersenne:
            print(f"  M{p} has a factor: {q}  ({len(str(q))} digits; found by "
                  f"{found_by.get((p, q), 'an import/ sheet')})")


if __name__ == "__main__":
    main()
