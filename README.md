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
| `tf` | every prime factor below 2^tf is known |
| `t` | ECM t-level per part (digits); absent when no ECM is recorded |
| `factors` | known prime factors by part, as decimal strings; factors at or above 2^(ceil(log2(p·q0)) + 20) are left out (q0 = smallest known factor), since they move log4 by less than ~2^-20/p relative |
| `log4.known` | log4(1 - phi/N) from the listed factors alone |
| `log4.mean`, `log4.sd` | the model's estimate once undiscovered factors are counted |

The model treats undiscovered factors of each part as a Poisson process above 2^tf with intensity 1/b per bit level
(about 1/d per decimal digit), each missed by ECM with probability exp(-work/C(d)), where C(d) is the work of a t_d.
It is sampled in 4000 worlds with the exponent as seed, so a rebuild gives the same numbers.

`data/` is generated: never edit it by hand.

## Where the data comes from

- `import/`: the Google Sheets exports as delivered: `old_tf_bounds.csv` (smallest known factor, or 2^TF depth when
  none is known), `bitdepths.csv` (TF depth for p <= 51203), `more_factors.csv` (factors for p <= 51203, bounds in
  log4), `largestconfirmed.csv` (p, log4 of a smallest factor whose bit level was rechecked), and
  `oversized_m4p_upto100k.tsv` (the ECM table for the 48 exponents below 100k with large factors).
- `logs/<machine>/<YYYY-MM>.jsonl`: each machine's append-only record of work done, one JSON event per line:

| event | fields | meaning |
|---|---|---|
| `tf` | p, lo, hi, factors | every candidate in [2^lo, 2^hi) tested; factors = primes found |
| `factor` | p, q | a prime factor found by any means |
| `ecm` | p, number, b1, b2, curves | curves run on `number`: M, W, LA (4^p+1), MW (2^(2p)-1) or ALL (2^(4p)-1) |
| `ecm_work` | p, part, work | effort known only as a total, in B1·curves of default-B2 curves |

Every event also has `by` (program or source) and `at` (UTC time). A machine only ever appends to its own folder, so
machines never conflict on logs.

## Tools

Python 3 with numpy and sympy. Each machine names its log folder once: `echo <name> > .machine` (not committed).

- `python3 tools/build.py`: rebuild `data/` from `import/` and `logs/`, checking every factor is a prime factor of
  N. A conflict in `data/` after a pull is resolved by rebuilding.
- `python3 tools/log_event.py factor <p> <q>` or `... curves <p> <number> <B1> <B2> <curves>`: log a result.
- `python3 tools/tf_run.py prepare|run|record ...`: trial factoring with the M4P build of mfaktc
  (`tools/mfaktc-m4p.patch`, applied to github.com/primesearch/mfaktc). `record` logs finished ranges as `tf`
  events. Exponents below 1000 are not supported.
- `python3 tools/next_work.py <gpu_hours> <jobs.csv>`: the TF bit levels expected to narrow log4 the most per GPU-hour
  under the model, written as jobs for `tf_run.py prepare`. Record finished runs and rebuild before asking again.

To share results: pull, log, rebuild, commit `logs/` and `data/` together, push.
