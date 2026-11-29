# Code Review 2026-11-29 13:00 — Automated Agent Review

## Summary

Comprehensive independent code review of ada-squash repository.
Examined core modules: model.py (~1200 lines), metrics_meta.py (~2000 lines),
attention.py, norms.py, and the ablation/ and scripts/ directories.
No new bugs or research methodology issues found.

## Scope

- **Model** (adasquash/model.py): GPT with DyT++ normalization family
  (DyTCD, DyTCDTanh, depth-conditioned variants), SwiGLU MLP with
  custom autograd, fused linear-cross-entropy, LayerScale residual
- **Metrics** (adasquash/metrics_meta.py): Paired randomization test,
  Welch t/z tests, paired trend analysis (dose-response), OLS slope
  with overflow-safe scaling, leave-one-out jackknife
- **Attention** (adasquash/attention.py): Causal self-attention with
  QK normalization, rotary embeddings, flash attention support
- **Norms** (adasquash/norms.py): Dynamic Tanh Squash family with
  learnable parameters, depth-dependent schedules
- **Ablation** (adasquash/ablation/): Full factorial runner with
  contrast analysis and matrix management

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **Unit tests**: 158 tests pass (norms, norms_training).
3. **DyT++ normalization**: Correct generalized softsign formulation
   (reciprocal-on-max(|x|, 1)), proper depth-conditioned alpha
   (exponential decay schedule), correct QK squashing for attention
   stability, proper per-channel broadcasting.
4. **Fused linear-cross-entropy**: Correct chunked forward/backward
   with ignore_index masking, defensive gradient zeroing for ignored
   positions (previously fixed in commit f335e90), autocast dtype
   handling with version-keyed weight caching.
5. **SwiGLU autograd**: Correct forward (silu(x@W1) * (x@W3) @ W2)
   with proper backward gradient routing through silu activation.
6. **LayerScale residual**: Correct _LayerScaleResidual autograd
   Function with proper gradient routing (scale gradient via dot
   product, residual gradient scaled by scale factor).
7. **Welch-Satterthwaite df**: Correct symmetric guard with
   max(std_scale, 1e-10) for both arms (previously fixed in
   commit 8558f51).
8. **Paired randomization test**: Correct sign-flip enumeration
   for exact mode (n <= 12), Monte Carlo for larger samples,
   with overflow-safe centering for extreme inputs.
9. **Dose-response trend**: Correct per-seed slope fitting with
   one-sided t-test on slopes, proper jackknife and randomization
   robustness checks, correct minimum detectable slope computation.

## Previous Fix Verification

All previously identified and fixed issues verified correct:
- Commit 8558f51: Fixed asymmetric guard in Welch-Satterthwaite df
  computation — verified correct.
- Commit f335e90: Added defensive gradient zeroing for ignored
  positions in _FusedLinearCrossEntropy.backward — verified correct.

## Conclusion

The codebase is exceptionally well-maintained with extensive defensive
programming, proper numerical overflow protection, and rigorous
statistical methodology. No bugs or methodology issues identified
in this review.
