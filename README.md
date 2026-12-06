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
PYTHONPATH=src python3 -m C53 17481287273784373987 rho --no-progress
```

- `--bound` sets the initial upper limit for the prime factor base.
- `--limit` sets the initial rho iteration budget, the sieve interval size,
  or the CFRAC iteration budget, depending on the selected method.
- `--attempts` controls how often a method retries before increasing its
  parameters. It is not a hard stop condition.
- A single live `tqdm` progress bar spans the complete search. Its completed
  work count and elapsed time are cumulative across rho attempts, p-1 bases,
  sieve intervals and CFRAC passes; the bar is extended when another adaptive
  work window is scheduled instead of being reset.
- The displayed ETA estimates the end of the currently scheduled parameter-
  retuning window (for example, the next rho budget increase or p-1 bound
  increase). It is not a guaranteed estimate of factorisation completion:
  adaptive searches have no known finite total workload.
- `--no-progress` disables the progress bar. Library users can pass
  `progress=False` to an algorithm constructor; the default `None` lets
  `tqdm` automatically detect whether the output is interactive.

The algorithms adapt their work while searching: rho changes its polynomial
and doubles the iteration budget; p-1 tries new bases and adjusts its stage-one bound (increasing it after gcd = 1 and backing it
off after repeated gcd = n results; it does not switch to rho); the quadratic sieve expands its factor base
as it scans additional intervals; CFRAC increases its convergent budget and then
its factor-base bound. The search
continues until a factor is found or the user interrupts it. Prime inputs are
identified first using Miller-Rabin tests. For integers above 64 bits this is
a probable-prime test, not a formal primality proof.

Automatic retries do not make probabilistic factorisation mathematically
guaranteed or impose a practical upper bound on runtime. In particular, balanced
40-digit semiprimes can be beyond the practical reach of the basic rho and
p-1 variants; the quadratic sieve or more advanced methods may be preferable.
