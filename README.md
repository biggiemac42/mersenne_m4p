# mersenne_m4p
Database of known factors and factorization efforts on numbers of the form (16^p-1)/15

N = (2^(4p) - 1) / 15 = M · W · L · A for prime p, where

| part | number |
|---|---|
| M | 2^p - 1 |
| W | (2^p + 1) / 3 |
| L | 2^p - 2^((p+1)/2) + 1 |
| A | 2^p + 2^((p+1)/2) + 1 |

L and A are the Aurifeuillian halves of 4^p + 1; whichever one 5 divides is taken divided by 5. The tracked quantity is log4(1 - phi(N)/N), taken over the prime factors of N other than 3 and 5.

## Reading the data

`data/` holds one file per 100,000 of p, one exponent per line, for every prime p up to `p_max` in `config.json`:

```json
"14563": {"tf": 59, "factors": {"M": ["251390007148528607"]}, "log4": {"known": -28.9013525, "mean": -28.8760609, "sd": 0.058}},
```

| field | meaning |
|---|---|
| `tf` | every prime factor below 2^tf is known; at least floor(log2(2p+1)), since every factor is 2kp+1 |
| `t` | ECM t-level per part (digits), GIMPS's included; absent for parts with no ECM known |
| `pm1` | per part, the [B1, B2] of its largest recorded P-1 run; absent for parts with none |
| `factors` | known prime factors by part, as decimal strings; factors at or above 2^(ceil(log2(p·q0)) + 20) are left out (q0 = smallest known factor), since they move log4 by less than ~2^-20/p relative |
| `log4.known` | log4(1 - phi/N) from the listed factors alone |
| `log4.mean`, `log4.sd` | the model's estimate once undiscovered factors are counted |
| `next` | the next step of each kind of work and how fast it narrows `log4.sd`; `best` names the fastest (below) |

`next` holds `tf: [rate, hours, bits]` (one more TF bit level, to 2^bits), `pm1: [rate, hours, number, B1, B2]` (the
next rung of `tools/steps.py`'s P-1 ladder on 2^p+1 or 4^p+1, whichever is faster) and
`ecm: [rate, hours, number, B1, curves]` (the curves that raise that number's least-searched part one t-level digit,
at the B1 for five digits further, with mprime's B2). `rate` is the first-order drop in `log4.sd` per hour of the
whole machine the costs were measured on (RTX 4090 for TF; P-1 and ECM on all 16 cores of a Ryzen 9 9950X, one job
per core), so the three compare directly; `hours` is the job's own GPU-hours or core-hours. Rates and hours have two
significant figures. Entries whose sd is 0 have no `next`.

The model treats undiscovered factors of each part as a Poisson process above 2^tf with intensity 1/b per bit level
(about 1/d per decimal digit), each missed by ECM with probability exp(-work/C(d)), where C(d) is the work of a t_d.
A part's ECM work is the larger of GIMPS's depth (`gimps_ecm.csv`) and its `ecm_work` totals, plus its `ecm` curves.
P-1 misses a factor q = 1 + 2pk (4pk for L and A) unless k is B1-smooth but for one prime up to B2, with the chance
given by Dickman's rho; a part's best P-1 run decides.
It is sampled in 4000 worlds with the exponent as seed, so a rebuild gives the same numbers.

`data/` is generated: never edit it by hand.

## Where the data comes from

- `import/`: the Google Sheets exports as delivered: `old_tf_bounds.csv` (smallest known factor, or 2^TF depth when
  none is known), `bitdepths.csv` (TF depth for p <= 51203), `more_factors.csv` (factors for p <= 51203, bounds in
  log4), `largestconfirmed.csv` (p, log4 of a smallest factor whose bit level was rechecked), and
  `oversized_m4p_upto100k.tsv` (the ECM table for the 48 exponents below 100k with large factors). Also
  `gimps_ecm.csv`: the ECM depth GIMPS has reached on M (p <= 1M: t25 when M has a known factor, t40 when not) and W
  (p <= 200k: t25), conservatively rounded; a part counts as factored when this database knows a factor of it. And
  `external_tf.csv`: TF depths others have reached on single parts. M: 2^68 for p <= 1M (GIMPS). W: 2^56 for
  p <= 1M, inferred from factordb, whose factors of 2^p+1 are as complete as GIMPS's of M up to 2^56 and stop
  there. The model searches each part from the deeper of these and `tf`.
- `logs/<machine>/<YYYY-MM>.jsonl`: each machine's append-only record of work done, one JSON event per line:

| event | fields | meaning |
|---|---|---|
| `tf` | p, lo, hi, factors | every candidate in [2^lo, 2^hi) tested; factors = primes found |
| `factor` | p, q | a prime factor found by any means |
| `ecm` | p, number, b1, b2, curves | curves run on `number`: M, W, LA (4^p+1), MW (2^(2p)-1) or ALL (2^(4p)-1), on top of any total |
| `ecm_work` | p, part, work | everyone's effort on the part, known only as a total, in B1·curves of default-B2 curves |
| `pm1` | p, number, b1, b2 | one P-1 run on `number` (as for `ecm`); b2 = b1 when stage 2 was not run |

Every event also has `by` (program or source) and `at` (UTC time). A machine only ever appends to its own folder, so
machines never conflict on logs.

## Tools

Python 3 with numpy and sympy. Each machine names its log folder once: `echo <name> > .machine` (not committed).

- `python3 tools/build.py`: rebuild `data/` from `import/` and `logs/`, checking every factor is a prime factor of
  N. A conflict in `data/` after a pull is resolved by rebuilding. It uses every core.
- `python3 tools/log_event.py factor <p> <q>`, `... curves <p> <number> <B1> <B2> <curves>` or
  `... pm1 <p> <number> <B1> <B2>`: log a result.
- `python3 tools/tf_run.py prepare|run|record ...`: trial factoring with the M4P build of mfaktc
  (`tools/mfaktc-m4p.patch`, applied to github.com/primesearch/mfaktc). `record` logs finished ranges as `tf`
  events. Exponents below 1000 are not supported.
- `python3 tools/pm1_run.py prepare|run|record ...`: P-1 with mprime, one worker per core (`--workers`,
  `--memory-mb` per worker). Jobs are `p,number,b1,b2`, with B1 at least 50000 (mprime's minimum); `record` logs
  `pm1` and `factor` events.
- `python3 tools/next_work.py <gpu_hours> <jobs.csv> [--core-hours H --pm1-jobs pm1.csv]`: the TF bit levels
  (GPU) and P-1 runs on 2^p+1 and 2^(2p)+1 (CPU) expected to narrow log4 the most per hour under the model, written
  as jobs for `tf_run.py prepare` and `pm1_run.py prepare`. Record finished runs and rebuild before asking again.
  It plans many steps per exponent and does not plan ECM; `next` in `data/` ranks single steps of all three.
- `tools/steps.py`: this machine's cost of each kind of work (fitted to mprime and mfaktc timings) and its value
  under the model, used by `build.py` and `next_work.py`.
- `python3 tools/factordb_import.py [--p-min P] [--p-max P] [--factorless]`: log the factors factordb.com knows that
  this database lacks (within the listed-factor bound). It reports any it finds below the recorded TF depth.
  `--factorless` looks up only exponents with no known factor, the ones whose log4 factordb's deep GIMPS factors
  can still move.
- `python3 tools/factordb_report.py [--p-min P] [--p-max P] [--dry-run] [--create] [--quota-share F]`: submit to
  factordb, anonymously, the known factors it lacks. Run it after logging new factors. `--create` also stores
  2^(4p)-1 for every exponent factordb lacks it for (7 new numbers each, against factordb's 5000 per 30 minutes; the
  server time it takes, ~5 s per exponent, is the tighter limit). Missing factors of 2^p-1 are listed at the end: factordb imports
  mersenne.ca's Mersenne factors, so these are probably new to GIMPS too and worth reporting at mersenne.org.

Both factordb tools look up 2^(4p)-1 for each exponent through `tools/factordb.py`, which keeps to factordb's rules
for scripts (one request at a time, a second apart, and a wait for the 30-minute window to reset once half of any
budget is used), so a pass over every exponent takes hours. factordb only knows numbers it has stored: 2^n-1 up to
about n = 2^21 (p up to ~524k), and only some beyond. Where 2^(4p)-1 is not stored, the tools use 2^p-1, 2^p+1 and
2^(2p)+1 instead. Without `--create`, factors whose part has no stored number (often L and A at large p) are
counted, not sent.

To share results: pull, log, rebuild, commit `logs/` and `data/` together, push.
