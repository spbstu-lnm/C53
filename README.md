# C53

Cryptography, fifth semester, laboratory work 3. The package contains four
integer-factorisation methods:

- Pollard rho (`C53.pollard_rho`);
- Pollard p-1 (`C53.pollard_p_minus_one`);
- quadratic sieve (`C53.quadratic_sieve`);
- continued fractions / CFRAC (`C53.continued_fraction`).

Each method returns a result object containing the factor (when found), elapsed
time, parameters and intermediate data needed for the laboratory report.

## Running

Install the runtime dependency and run from the repository root:

```console
python3 -m pip install -r requirements.txt
```

```console
PYTHONPATH=src python3 -m C53 17481287273784373987 rho
PYTHONPATH=src python3 -m C53 17481287273784373987 cfrac --bound 1000 --limit 50000
PYTHONPATH=src python3 -m C53 17481287273784373987 qs --stop-on-eta
PYTHONPATH=src python3 -m C53 17481287273784373987 cfrac --stop-on-eta --no-progress
PYTHONPATH=src python3 -m C53 17481287273784373987 rho --no-progress
```

- `--bound` sets the initial upper limit for the prime factor base.
- `--limit` sets the initial rho iteration budget, the sieve interval size,
  or the CFRAC iteration budget, depending on the selected method.
- `--attempts` controls how often a method retries before increasing its
  parameters. It is not a hard stop condition.
- A single live `tqdm` status line spans the complete search. It shows a
  fixed-width attempt counter, cumulative elapsed time, the global work bar
  and a heuristic ETA to a factor. Its layout does not change as counters grow.
- Detailed values such as `work_total`, `budget`, the current bound, divisor
  and smooth-relation count are printed separately to stdout every five seconds.
  They do not update the status line.
- Pollard rho estimates work using the balanced-semiprime heuristic
  `O(n^(1/4))`. The quadratic sieve and CFRAC extrapolate from the observed
  smooth-relation rate. Pollard p-1 estimates the probability that exactly
  one of `p-1` and `q-1` is `B`-smooth using the Dickman function, then combines
  the expected number of random bases with a measured per-base time scaled by
  the `O(B*k^2)` classical bit-complexity proxy (`k = bit_length(n)`). The
  model is checked against the complete unsuccessful attempt history; if that
  history is very unlikely under the model, the factor-time ETA is suppressed.
  Timing is calibrated from the median of at least five recent attempts
  normalised by `B*k^2`. The model still assumes a balanced semiprime and
  independent random smoothness, ignores bases whose powers are also 1 modulo
  the non-smooth factor, and only estimates random-base trials at fixed `B`,
  not the adaptive future sequence of bounds.
- `--no-progress` disables the progress bar. Library users can pass
  `progress=False` to an algorithm constructor; the default `None` lets
  `tqdm` automatically detect whether the output is interactive.
- `--stop-on-eta` is available for `qs` and `cfrac`. It stops the search as
  soon as the progress reporter has enough elapsed-time and smooth-relation
  data to display a measurable ETA, then prints the collected partial report
  and the current heuristic estimate. The result status is `eta_ready`, not
  `success`: no factorization is claimed unless a non-trivial divisor was found.
  This option also works with `--no-progress` because ETA calculation is
  independent of terminal rendering. The corresponding library option is
  `stop_on_eta=True` on `QuadraticSieve` and `ContinuedFractionFactorization`.
- On Ctrl+C, all four factorisation methods return an `interrupted` result
  and print a partial report before the CLI exits with code 130. The report
  retains completed attempts/iterations, the current factor-base history,
  smooth relations, and the remaining-work estimate where the method supports
  a meaningful heuristic.

The algorithms adapt their work while searching: rho changes its polynomial
and doubles the iteration budget; p-1 tries new bases and adjusts its stage-one
bound (increasing it after gcd = 1 and backing it off after repeated gcd = n
results; it does not switch to rho); the quadratic sieve expands its factor base
as it scans additional intervals; CFRAC increases its convergent budget and then
its factor-base bound. The search continues until a factor is found or the user
interrupts it. Prime inputs are
identified first using Miller-Rabin tests. For integers above 64 bits this is
a probable-prime test, not a formal primality proof.

Automatic retries do not make probabilistic factorisation mathematically
guaranteed or impose a practical upper bound on runtime. In particular, balanced
40-digit semiprimes can be beyond the practical reach of the basic rho and
p-1 variants; the quadratic sieve or more advanced methods may be preferable.
