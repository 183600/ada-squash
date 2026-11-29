# Code Review 2026-11-29 08:00 — Automated Agent Review

## Summary

Comprehensive code review of all ada-squash source files. Found and fixed
**1 bug** in the Welch-Satterthwaite degrees of freedom computation where
the two arms used inconsistent numerical guards.

## Bug Fixed: Asymmetric guard in Welch-Satterthwaite df computation

### Affected File
- `adasquash/metrics_meta.py` (line ~709) — `welch_t_one_sided()` function

### Root Cause
In the Welch-Satterthwaite degrees of freedom formula:

```python
var_a = (sa / max(std_scale, 1e-10)) ** 2 / max(na, 1e-10)
var_b = (sb / std_scale) ** 2 / nb       # ← inconsistent: no guard
```

The formula normalizes both arms' standard deviations by `std_scale = max(sa, sb)`
to prevent overflow in the squared-variance ratio. However, `var_a` uses
`max(std_scale, 1e-10)` as the divisor while `var_b` uses plain `std_scale`.
The Welch-Satterthwaite formula is symmetric in the two arms; the guards
should be identical.

While this bug is unlikely to affect results in practice (when `std_scale` is
very small, `se` is typically also near zero and the code takes the `se == 0`
branch instead), it violates the symmetry of the formula and could produce
incorrect df values in pathological edge cases.

### Fix Applied
Changed `var_b` to use the same guard as `var_a`:

```python
var_a = (sa / max(std_scale, 1e-10)) ** 2 / max(na, 1e-10)
var_b = (sb / max(std_scale, 1e-10)) ** 2 / max(nb, 1e-10)  # ← fixed
```

### Impact
The Welch t-test is the unpaired fallback for arms that do not share held-out
samples. An incorrect df would affect the t-critical value used for the
confidence interval and p-value, potentially leading to wrong significance
conclusions in edge cases. The paired t-test (the repo's primary test) is
not affected.

## Additional Checks Performed

- Syntax validation (py_compile): No errors in any Python file
- `model.eval()`/`model.train()` patterns: All correct
  - `adasquash/diagnostics.py`: `if was_training: model.train()` is conditional
    state restoration, not erroneous
  - `adasquash/ablation/runner.py`: Proper eval→train transitions between
    validation and training phases
  - `scripts/train_moe_tiny.py`: Correct eval/train cycle management
- `except BaseException` patterns: All legitimate (atomic file operations and
  training cleanup that re-raise)
- Statistical methods: Properly implemented with correct t-critical values,
  confidence intervals, and multiple comparison corrections
- Meta-analysis methods: Correctly implemented with proper variance weighting
  (except the asymmetric guard fixed above)
- Randomization test: Correct sign-flip enumeration with exact/Monte-Carlo
  boundary at `exact_max`
- Data contamination checking: Comprehensive decontamination pipeline
- Division-by-zero guards: All critical paths protected
- Detach patterns: All legitimate (logging, diagnostic, and evaluation use)

## Conclusion

One real bug found and fixed. The remaining codebase is well-maintained with
extensive defensive programming. No other issues identified.
