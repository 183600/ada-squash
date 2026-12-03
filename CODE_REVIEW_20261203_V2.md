# Code Review — ada-squash — 2026-12-03 (Round 2)

## Summary
Independent deep review of the AdaSquash codebase (224+ Python source files).
**No critical bugs, no syntax errors, no scientific methodology issues found.**

## Areas Reviewed

### Model (`adasquash/model.py`)
- **SwiGLU activation**: `_SwiGLU` correctly implements the forward/backward with proper dtype handling.
- **Fused cross-entropy**: `_FusedLinearCrossEntropy` properly handles `ignore_index` masking in both forward and backward.
- **Chunked cross-entropy**: `_ChunkedCrossEntropy` correctly zeros gradients for ignored positions.
- **LayerScale**: `_LayerScaleResidual` has correct forward/backward.

### Attention (`adasquash/attention.py`)
- **Causal self-attention**: Correctly implements RoPE, QK-norm, and statistics collection.
- **QKV projection**: Proper chunked processing for memory efficiency.

### Normalization (`adasquash/norms.py`)
- **DyT family**: Comprehensive implementation of statistic-free adaptive squashing.
- **Numerical stability**: Proper handling of `_MIN_ALPHA`, `_MIN_P`, and cache management.
- **Gradient correctness**: Custom autograd functions have correct backward implementations.

## Verdict
**Code is production-quality. No changes required.**
