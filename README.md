# mersenne_m4p

Database of known factors and factorization efforts on numbers of the form (16^p-1)/15 for p < 1M.

These numbers arise in the protection mechanism of the Freudenthal problem with lower bound 3. The primary reason a sum fails to give a solution is because of "overcrowding" between multiple candidate solution pairs. When enumerating candidate solution pairs, any pair with a product that splits into factors whose sum is 4 + composite can be discarded, improving the likelihood of other pairs being a solution. Specifically, the candidate solution pairs (2^k\*A, B), for a sum S which has GCD(S-4, 2^k-1) = d > 1 admit the alternate factorization (2^k\*B, A), and the new sum is S + m*(2^k-1) for some m. Then collecting the common factor of d, we show this pair can be discarded (via Mersenne protection). Similarly, the same pair and alternate factorization for a sum S which has GCD(S+4, 2^k+1) = d > 1 can have the new sum written as -S + m*(2^k+1), giving the same conclusion (via Fermat protection). When looking for sums with high protection levels equal to 2p for some prime p, we require the sum to satisfy a Chinese Remainder Theorem congruence built on factors of (2^(2p)-1) * (2^(2p)+1), the numbers of interest in this repository.

Each of the two terms additionally splits into two further factors. 4^p-1 = (2^p-1) * (2^p+1) is the classical Mersenne and Wagstaff numbers, the latter divisible by 3. 4^p+1 admits an Aurifeuillian factorization as (2^p-2^q+1) * (2^p+2^q+1) where q = (p+1)/2. One of these factors is divisible by 5. In this database, the factors are labeled by which term they come from, using the labels M, W, L and A respectively.

`data/` holds a file for each set of exponents within a 100k range. The content per exponent is:
- list of known factors grouped by label (excluding factors that are "too large", more on this below)
- current TF depth
- current ECM T level
- current P-1 highest bounds searched
- log4 of "natural density of values which include 2p protection at this p" (both a base value assuming all factors have already been found, and mean/sd when modeling unknown factors)
- most valuable next work sorted by how quickly it reduces the sd of the log of modeled natural density
- 99.9% confidence bound below which no factor is missing, in bits

For human eyes, the folder `data_pretty/` tries to have better signal to noise ratio.  The content per exponent is:
- 99.9% confidence bound below which no factor is missing, in scientific notation with one significant digit
- list of known factors increasing

There is a cap on factors at 2^20\*p\*q where p is the exponent and q is the smallest factor of (16^p-1)/15. This typically excludes factors that would change the log by less than 10^-6.

The model: all factors of (16^p-1)/15 must take the form 2pk+1. The chances such a value is prime comes from Prime Number Theorem. The chances such a value is a divisor of (16^p-1)/15 come from Fermat's Little Theorem along with the assumption that if a prime q divides a product of N similarly sized terms, it has a 1/N chance of dividing each one. E.g. for k=6, FLT dictates 12p+1 must divide 64^p+1, but of the three similarly sized pieces of 64^p+1 (4^p+1, 4^p+2^p+1, 4^p-2^p+1), only the first one places the factor within 16^p-1, leading to a 1/3 chance of being a divisor of our target number. Carrying these statistics to their logical conclusion indicates that the expected size of the log4 term is -2/(3 * ln2) * ln(2p) + o(ln(p))

The natural density of values which are protected at every level up to some maximum K = 2p, is eerily close to 2^(-K) = 4^(-p). This closeness leads to a race between maximally protected sums and candidate solution pairs that escape the protection. Between p = 2267 and p = 7993, the race is firmly won by the candidate solution pairs, leading to overcrowding and next to no solutions. Then there is a burst of primes where the protected sums win, followed by many orders of magnitude where the overcrowding wins again. The long term behavior assuming the model is correct, seems to be that protected sums win again (and stay winning) after p ~ 10^10, values which this repository doesn't pretend to hope to track. To view this race, we can plot the sum p + cumulative log4 values against p. The claim in the model is that this eventually goes positive again.

Clearly, unfactored exponents are the source of the most uncertainty. To that end, any factor from p=51217 is the most wanted number, the smallest exponent with no factor.

Some vibe coded tools exist to scrape this data and turn it into optimal work for programs like mprime and mfaktc (which must be modified to allow it to find factors of 16^p-1 rather than just M or W alone). Similarly, there are log scraping tools that turn reports from those programs into direct updates to the contents of `data/`. Ideally, nobody has to ever edit `data/` by hand. I welcome any contributions of logs or any form of proven work that contributes to the factor lists and effort levels recorded within.

Factors are shared with factordb as they are found, within polite rate limits.
