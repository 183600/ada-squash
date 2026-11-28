# Code Review Report — ada-squash (2026-11-29 Automated Agent Review)

## Summary
Deep review of the ada-squash codebase covering model architecture, attention mechanisms,
normalization layers, training pipeline, and statistical methodology.

## Issues Found & Fixed

### BUG FIX: Missing defensive gradient zeroing in `_FusedLinearCrossEntropy.backward`
- **File**: `adasquash/model.py`
- **Severity**: Low-Medium (defensive programming consistency)
- **Description**: The `_ChunkedCrossEntropy.backward` method includes an explicit
  `probs[~valid[start:end]] = 0.0` step to ensure ignored positions receive exactly zero
  gradients. The `_FusedLinearCrossEntropy.backward` method lacked this defensive step.
  While the existing `keep`/`neg_keep` masking mathematically produces ~0 gradients for
  ignored positions, the explicit zeroing guards against numerical drift and maintains
  consistency with the chunked implementation.
- **Fix**: Added `buf[~valid[start:end]] = 0.0` after the `scatter_add_` operation in
  `_FusedLinearCrossEntropy.backward`, matching the pattern in `_ChunkedCrossEntropy.backward`.

## Areas Reviewed — No Issues Found

1. **Attention mechanism** (`adasquash/attention.py`): `CausalSelfAttention` correctly
   implements causal masking, QK-norm variants (RMSNorm, DyTQK), RoPE, and logit
   statistics collection. The unbind vs slice path is correct for all qk_norm configurations.

2. **Normalization layers** (`adasquash/norms.py`): DyT++ family implementations
   (DyT, DyT-S, DyT-P, DyT-C, DyT-D, DyT-CD) are numerically stable with proper
   gradient computation through custom autograd functions.

3. **Cross-entropy implementations**: Both chunked and fused linear-cross-entropy
   correctly handle `ignore_index` masking, dtype promotion for mixed precision,
   and gradient scaling. The `_valid_target_mask` properly handles uint8 targets.

4. **SwiGLU MLP**: Correct forward/backward through `silu(x @ W1) * (x @ W3) @ W2`
   with proper autocast dtype handling.

5. **LayerScale residual**: Custom autograd function correctly routes gradients.

6. **Model architecture** (`GPT` class): Weight tying, RoPE complex buffer preservation
   in `_apply`, gradient checkpointing with RNG state preservation, and position
   embedding handling are all correct.

7. **Scientific methodology**: The experimental design with factorial ablation
   (norm variants × depth schedules), proper train/val/test separation, and
   statistical analysis framework is sound.

## Conclusion
One defensive programming fix applied. The codebase demonstrates high engineering
quality with extensive validation, proper numerical stability handling, and
well-structured scientific experiment design.
