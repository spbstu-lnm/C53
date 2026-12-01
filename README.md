# C53

Cryptography, fifth semester, laboratory work 3.  The package contains four
integer-factorisation methods from task 3:

- Pollard rho (`C53.pollard_rho`);
- Pollard p-1 (`C53.pollard_p_minus_one`);
- quadratic sieve (`C53.quadratic_sieve`);
- continued fractions / CFRAC (`C53.continued_fraction`).

Each method returns an object containing the factor (if found), elapsed time,
parameters and intermediate data needed in the report.  The quadratic methods
also retain their factor base, smooth relations and values `s`, `t`.

Run from the repository root, for example:

```console
PYTHONPATH=src python3 -m C53 17481287273784373987 rho --limit 100000
PYTHONPATH=src python3 -m C53 17481287273784373987 cfrac --bound 1000 --limit 10000
```

`--bound` sets the upper limit of the prime factor base for all methods;
`--limit` bounds the number of rho iterations or the number of values examined
by a quadratic method. `--attempts` limits retries: p-1 uses new bases, the
quadratic sieve advances to the next interval, and CFRAC expands its factor
base after an unsuccessful pass.
