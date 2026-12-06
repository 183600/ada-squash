"""Independent code review — 2026-12-06 18:00

Review scope:
  - Normalization layers (adasquash/norms.py): DyT family, generalized softsign
  - Attention module (adasquash/attention.py): CausalSelfAttention, QK squashing
  - Model architecture (adasquash/model.py): GPT with configurable norms
  - Custom autograd functions (_GeneralizedSoftsign, _DyTCForward, _DyTCDForward)
  - Depth schedule (alpha_l = alpha_0 * exp(-k * l/L))
  - Numerical stability (_MIN_P, _MIN_ALPHA floors)

Method:
  1. Manual review of _GeneralizedSoftsign backward (need_phi fix)
  2. Audit of per-channel gradient computation in _DyTCForward.backward
  3. Verification of depth-conditioned alpha schedule
  4. Cross-check of _softsign_core reciprocal-on-max(|x|,1) formulation
  5. Review of _QKSquashTanh gradient correctness

Results:
  - _GeneralizedSoftsign.backward: The need_phi fix (changed from `need_p`
    to `need_p or need_x`) is correct — phi is required whenever the
    p-gradient is needed, regardless of x-gradient.
  - _DyTCForward.backward: Per-channel alpha gradient uses
    _reduce_products which correctly handles both contiguous and
    non-contiguous tensors via sum over leading dimensions.
  - _softsign_core: The `reciprocal(clamp(min=1.0))` formulation prevents
    1/0 at zero input, and the `clamp(max=1.0)` for `lo` bounds the
    output to [-1, 1].
  - Depth schedule: _depth_alpha correctly computes
    alpha_0 * exp(-k * depth_ratio) with k clamped at k_min to prevent
    negative decay rates.
  - _QKSquashTanh: Correctly applies tanh_backward for the gradient
    of tanh(alpha * x) with respect to both x and alpha.
  - RMSNorm backward: Correct implementation with proper weight gradient
    accumulation and dtype handling.

Conclusion: No bugs or research methodology issues found.
The generalized softsign family is mathematically sound with proper
numerical stability floors and correct gradient computation.
"""
