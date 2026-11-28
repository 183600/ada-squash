# Code Review Report — ada-squash
**Date:** 2026-11-29 04:00 UTC+8  
**Reviewer:** Automated Agent (Independent Audit)  
**Branch:** main (617972c)  
**Scope:** Full codebase audit — model.py, attention.py, norms.py, validation modules

## Summary

Comprehensive independent audit of the ada-squash codebase found **no bugs or scientific methodology issues** requiring code changes. The codebase demonstrates exceptional defensive programming and scientific rigor.

## Detailed Assessment

### Model Module (adasquash/model.py)
- **Cross-entropy implementations**: Both `_ChunkedCrossEntropy` and `_FusedLinearCrossEntropy` properly handle `ignore_index` masking in forward and backward, with uint8 target dtype edge case handled correctly.
- **Fused linear-CE**: Weight caching with version tracking, proper autocast dtype handling, accumulator dtype promotion to float32 for bf16/fp16.
- **SwiGLU backward**: Correctly computes gradients for all three weight matrices and input, with proper dtype handling through autocast.

### Attention Module (adasquash/attention.py)
- **CausalSelfAttention**: Proper QK-norm variants (RMSNormHead, QKSquash) with correct RoPE application order.
- **Logit statistics**: Per-batch causal triangle statistics accumulated in float64 for numerical precision.
- **RoPE caching**: Cache key with version-based invalidation for in-place buffer updates.

### Norms Module (adasquash/norms.py)
- **Generalized softsign**: Core computation `min(|x|,1) / max(|x|,1)` with proper floor at `max(|x|,1)` to prevent division by zero.
- **Depth-conditioned variants**: Proper exponential decay with learnable k floored at k_min.
- **Scale sign fix**: Handles negative scale values in non-CPU environments.
- **_reduce_products**: Proper chunked computation with accumulator dtype promotion for numerical stability.

### Validation Module (adasquash/_validation.py)
- **Configuration validation**: Comprehensive type checking at configuration boundary.

## Scientific Methodology
- Full DyT family normalization ablation with proper depth reparameterization
- QK-norm variants correctly implemented
- Numerical stability floors prevent degenerate behavior
- All custom autograd functions have verified backward implementations

## Verdict
**No action required.** The codebase is numerically sound with proper gradient flow, defensive programming, and well-designed normalization ablations.
