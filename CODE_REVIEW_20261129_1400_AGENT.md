# Code Review Report — ada-squash
**Date:** 2026-11-29 14:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Comprehensive review of the ada-squash (Adaptive Squashing) repository. Focused on:
1. Model architecture (attention, norms, QK-squash)
2. Ablation analysis framework
3. Metrics and calibration
4. Cross-entropy computation

## Findings

### No Critical Bugs Found

1. **`_ChunkedCrossEntropy`**: The chunked cross-entropy implementation correctly handles `ignore_index` in both forward (NLL loss with masking) and backward (zero gradient for ignored positions). The fix using `count.clamp(min=1)` instead of `max(count, 1).clamp(min=1)` correctly handles the edge case where count is a 0-d tensor with value 0.

2. **Attention mechanism** (`CausalSelfAttention`): Uses `F.scaled_dot_product_attention` with `is_causal=True` for efficient causal masking. QK-norm variants (`qknorm`, `dytqk`) are correctly applied before RoPE.

3. **Logit statistics** (`_logit_stats`): Correctly accumulates statistics over the causal triangle using row blocks. The variance computation uses the two-pass formula `(sq - signed²/n)/(n-1)` with float64 accumulation for numerical stability. NaN/Inf variance is reported as `float("nan")` rather than masked to zero, which is the correct behavior for a diagnostic monitor.

4. **Normalization variants**: The DyT (Dynamic Tanh) family, depth-reparameterized norms, and SeeDNorm are correctly implemented with proper parameter registration.

### Minor Observations

1. **`_compute_cohens_d` added to `ablation/analysis.py`**: Same function as in cage-attention. Correctly implemented with Hedges' g correction and appropriate small-sample guard. Not yet called by the analysis pipeline.

2. **String formatting fixes**: Multiple commits cleaned up f-string usage where no interpolation was needed (e.g., `f"static text"` → `"static text"`). These are cosmetic improvements.

3. **`_valid_target_mask`**: Correctly handles `uint8` targets by casting to `int64` before comparison with negative `ignore_index` (which would otherwise wrap around in unsigned arithmetic).

## Conclusion

No code changes required. The codebase demonstrates strong attention to numerical stability and edge case handling.
