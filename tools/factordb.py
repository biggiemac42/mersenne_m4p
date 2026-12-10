"""Client for factordb.com's JSON-RPC API, paced the way factordb asks of scripts.

factordb's rules: a few requests per second, at most 3 at once, a pause after HTTP 429 (repeated refusals block the
address for an hour), and per-connection budgets per 30-minute window. Requests go one at a time, REQUEST_GAP_S
apart, and wait for the window to reset once any budget passes QUOTA_SHARE of its cap. Requests are anonymous.
"""
import collections
import glob
import json
import os
import time
import urllib.error
import urllib.request

import m4p

RPC = "https://factordb.com:4059/rpc"
USER_AGENT = "m4p-factor-import/1.0"
BATCH = 25
REQUEST_GAP_S = 1.0
PAUSE_AFTER_429_S = 600
OUTAGE_WAITS_S = (60, 300, 900, 1800)
QUOTA_CHECK_EVERY = 20
# Expensive requests (creating numbers) check sooner: after this much server time or this many new numbers.
CHECK_AFTER_MS = 60_000
CHECK_AFTER_IDS = 250
QUOTA_SHARE = 0.5


def ledger_dir():
    return os.path.join(m4p.REPO, "factordb")


def read_ledger():
    """{p: primes of 2^(4p)-1 that factordb is known to hold}, from every machine's factordb/<machine>.jsonl (lines
    {p, q: [...], how, at})."""
    held = collections.defaultdict(set)
    for path in sorted(glob.glob(os.path.join(ledger_dir(), "*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    entry = json.loads(line)
                    held[entry["p"]].update(int(q) for q in entry["q"])
    return held


def append_ledger(entries, how):
    """Add [(p, primes)] to this machine's ledger as held by factordb; `how` says how we know (listed, reported...)."""
    at = m4p.utc_now()
    text = "".join(json.dumps({"p": p, "q": [str(q) for q in sorted(qs)], "how": how, "at": at},
                              separators=(",", ":")) + "\n" for p, qs in entries if qs).encode()
    if not text:
        return
    os.makedirs(ledger_dir(), exist_ok=True)
    # One O_APPEND write, as in m4p.append_events.
    fd = os.open(os.path.join(ledger_dir(), f"{m4p.machine_name()}.jsonl"),
                 os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if os.write(fd, text) != len(text):
            raise OSError("short write to the factordb ledger")
    finally:
        os.close(fd)


class Refused(Exception):
    """factordb refused twice in a row or stayed unavailable; `resume` is the first exponent not fully handled."""

    def __init__(self, resume=None):
        super().__init__(f"factordb refused or unavailable; resume from p={resume}")
        self.resume = resume


class Client:
    def __init__(self, quota_share=QUOTA_SHARE):
        self.quota_share = quota_share
        self.requests = 0
        self.used = collections.Counter()
        self.at_check = collections.Counter()

    def _post(self, body):
        req = urllib.request.Request(RPC, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        refusals, outages = 0, 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    answer = json.load(resp)
                    resources = resp.headers.get("X-Fdb-Resources", "")
                break
            except urllib.error.HTTPError as err:
                if err.code == 429:
                    refusals += 1
                    if refusals > 1:
                        raise Refused
                    print(f"factordb refused (429); pausing {PAUSE_AFTER_429_S} s", flush=True)
                    time.sleep(PAUSE_AFTER_429_S)
                    continue
                if err.code < 500:
                    raise
                problem = f"HTTP {err.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
                problem = str(err)
            # The server or the network is down for a while; wait it out, then give up with a resume point.
            if outages == len(OUTAGE_WAITS_S):
                raise Refused
            print(f"factordb unavailable ({problem}); retrying in {OUTAGE_WAITS_S[outages]} s", flush=True)
            time.sleep(OUTAGE_WAITS_S[outages])
            outages += 1
        for key, value in (kv.split("=") for kv in resources.replace(" ", "").split(",") if "=" in kv):
            self.used[key] += int(value)
        time.sleep(REQUEST_GAP_S)
        return answer

    def _wait_for_quota(self):
        q = self._post({"jsonrpc": "2.0", "id": 0, "method": "quota_status", "params": {}})["result"]
        budgets = [("wall", q["wall_used_ms"], q["wall_cap_ms"]), ("bytes", q["bytes_used"], q["bytes_cap"]),
                   ("ids", q["ids_used"], q["ids_cap"])]
        full = [f"{name} {used}/{cap}" for name, used, cap in budgets if used > self.quota_share * cap]
        if full:
            print(f"factordb budget past {self.quota_share:.0%} ({', '.join(full)}); waiting {q['reset_secs']} s",
                  flush=True)
            time.sleep(q["reset_secs"] + 5)

    def batch(self, calls):
        """Run [(method, params)] as one request; returns each call's result, or {"error": ...}."""
        since = self.used - self.at_check
        if (self.requests % QUOTA_CHECK_EVERY == 0 or since["time_ms"] > CHECK_AFTER_MS
                or since["ids"] > CHECK_AFTER_IDS):
            self._wait_for_quota()
            self.at_check = self.used.copy()
        self.requests += 1
        answer = self._post([{"jsonrpc": "2.0", "id": i, "method": m, "params": prm}
                             for i, (m, prm) in enumerate(calls)])
        by_id = {r["id"]: r for r in answer}
        return [by_id.get(i, {}).get("result") or {"error": by_id.get(i, {}).get("error", "no answer")}
                for i in range(len(calls))]

    def known_primes(self, exponents):
        """Yield (p, primes other than 3 and 5, digit counts of primes sent only as a preview, errors, targets) for
        each exponent in order, from what factordb knows of 2^(4p)-1. targets maps each part to a stored number
        that holds it ({"expr": ...}), or None if factordb has none. Raises Refused with the exponent to resume
        from.

        factordb only knows a number it has stored (2^n-1 up to about n = 2^21, beyond that only some), and a
        stored 2^(4p)-1 carries the factors of its stored divisors. When 2^(4p)-1 is not stored, its divisors
        2^p-1 (M), 2^p+1 (W) and 2^(2p)+1 (L, A) are looked up instead."""
        queue = collections.deque((p, {"expr": f"2^{4 * p}-1"}, m4p.PARTS, True) for p in exponents)
        pending = collections.Counter(exponents)
        acc = {}
        while queue:
            chunk = [queue.popleft() for _ in range(min(BATCH, len(queue)))]
            try:
                results = self.batch([("get_factors", {"target": t}) for _, t, _, _ in chunk])
            except Refused:
                raise Refused(min(item[0] for item in chunk + list(queue)))
            for (p, target, parts, top), r in zip(chunk, results):
                primes, previews, errors, targets = acc.setdefault(p, (set(), [], [], dict.fromkeys(m4p.PARTS)))
                pending[p] -= 1
                if "error" in r:
                    errors.append(r["error"])
                    continue
                if top and r.get("id", {}).get("kind") != "stored":
                    if parts == m4p.PARTS:
                        fallback = [(p, {"expr": f"2^{p}-1"}, ("M",), True),
                                    (p, {"expr": f"2^{p}+1"}, ("W",), True),
                                    (p, {"expr": f"2^{2 * p}+1"}, ("L", "A"), True)]
                        queue.extendleft(reversed(fallback))
                        pending[p] += len(fallback)
                    continue
                if top:
                    targets.update(dict.fromkeys(parts, target))
                for f in r["factors"]:
                    if f["status"] == "X":
                        # Part of a large factor tree the answer left unexpanded.
                        queue.appendleft((p, {"id": f["fid"]}, parts, False))
                        pending[p] += 1
                    elif f["status"] in ("P", "PRP"):
                        if "tail" in f:
                            previews.append(f["digits"])
                        elif int(f["base"]) not in (3, 5):
                            primes.add(int(f["base"]))
            for p in [p for p in acc if pending[p] == 0]:
                yield (p, *acc.pop(p))
