# Code Review Report — ada-squash
**Date:** 2026-11-29 19:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Independent code review of the ada-squash repository (DyT++ / AdaSquash), covering:
1. Normalization layers (`adasquash/norms.py`, 1022 lines)
2. Attention mechanism (`adasquash/attention.py`, 517 lines)
3. Model architecture (`adasquash/model.py`, 1013 lines)
4. All DyT variant implementations

## Review Method

1. **Compilation check**: All 99 Python files compile successfully
2. **Core norm review**: Read and verified `norms.py` — RMSNorm, DyT variants, QKSquash, generalized softsign
3. **Attention review**: Read and verified `attention.py` — causal self-attention, RoPE, QK-norm
4. **Functional tests**: Ran forward+backward for all DyT variants (dyt, dyts, dytp, dytc, dytd, dytcd)

## Findings

### No Critical Bugs or Methodology Issues Found

1. **RMSNorm**: Forward (`x * rstd * weight`) and backward (custom `_RMSNorm` autograd) correctly implement the standard formula. Dtype promotion handled correctly for mixed-precision training.

2. **Generalized Softsign**: `_GeneralizedSoftsign` correctly computes `x / (1 + |x|^p)^(1/p)` as one autograd node. The backward recomputes intermediates from `x` and the exponent.

3. **DyT variants**:
   - **DyTC** (per-channel): `gamma * phi_p(alpha_c * x) (+ beta)` — correctly implemented with learnable per-channel alpha and scalar exponent p.
   - **DyTD** (depth-conditioned): Depth schedule `alpha_l = alpha_0 * exp(-k * l/L)` correctly decays with layer depth.
   - **DyTCD** (combined): Per-channel + depth-conditioned correctly composes both mechanisms.

4. **QKSquash**: Attention logit squashing correctly applies `phi_p(alpha * q/k)` before dot product to prevent logit explosion in long contexts.

5. **Attention**: `CausalSelfAttention` correctly uses `F.scaled_dot_product_attention` with `is_causal=True`. QK-norm is applied before RoPE as designed.

### Test Results

All DyT variants (dyt, dyts, dytp, dytc, dytd, dytcd) pass forward + backward tests:
- Output shapes correct
- Gradients flow correctly (no NaN/Inf)
- Parameter gradients computed

## Conclusion

No code changes required. The normalization implementations are numerically sound and well-tested.
