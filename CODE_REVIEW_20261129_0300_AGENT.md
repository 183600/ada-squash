# Code Review Report — ada-squash
**Date:** 2026-11-29 03:00 UTC+8  
**Reviewer:** Automated Agent  
**Branch:** local_main (f335e90)  
**Scope:** Full codebase audit (model, attention, norms, validation modules)

## Summary

Comprehensive review of the ada-squash codebase found **no unfixed bugs or scientific methodology issues**. All previously identified issues have been properly addressed in recent commits.

## Previously Fixed Issues (Verified)

1. **Defensive gradient zeroing in `_FusedLinearCrossEntropy.backward`** (commit f335e90): Added explicit zeroing for ignored positions (`buf[~valid[start:end]] = 0.0`) to guard against numerical drift, matching the defensive step already present in `_ChunkedCrossEntropy.backward`. Both backward paths now properly zero gradients for `ignore_index` positions.

## Code Quality Assessment

### Model Module (`adasquash/model.py`)
- **Cross-entropy implementations**: Both `_ChunkedCrossEntropy` and `_FusedLinearCrossEntropy` properly handle:
  - `ignore_index` masking in forward (loss computation) and backward (gradient computation)
  - uint8 target dtype edge case (cast to int64 before comparison with negative ignore_index)
  - Proper gradient scaling by valid target count
- **Fused linear-CE**: Weight caching with version tracking, proper autocast dtype handling, accumulator dtype promotion to float32 for bf16/fp16.

### Attention Module (`adasquash/attention.py`)
- **CausalSelfAttention**: Proper QK-norm variants (RMSNormHead, QKSquash) with correct RoPE application order.
- **Logit statistics**: Per-batch causal triangle statistics (mean, abs_mean, abs_max, std) accumulated in float64 for numerical precision.
- **RoPE caching**: D6 cache key (data_ptr + shape + device + dtype) with version-based invalidation for in-place buffer updates.

### Norms Module (`adasquash/norms.py`)
- **Generalized softsign**: Core computation `min(|x|,1) / max(|x|,1)` with proper floor at `max(|x|,1)` to prevent division by zero.
- **Depth-conditioned variants**: `DyT-D`, `DyT-CD` with exponential decay `alpha_l = alpha_0 * exp(-k * depth_ratio)`.
- **Learnable k with floor**: `_effective_decay_rate` properly clamps `k` at `k_min` to prevent negative decay (which would cause alpha to grow with depth).
- **Scale sign fix**: `_scale_needs_sign_fix` handles negative scale values in non-CPU environments.

### Validation Module (`adasquash/_validation.py`)
- **Configuration validation**: Comprehensive type checking at configuration boundary to prevent silent type coercion bugs.

## Scientific Methodology Assessment

- **Normalization ablation**: Full DyT family (DyT, DyT-S, DyT-P, DyT-C, DyT-D, DyT-CD) with proper depth reparameterization.
- **QK-norm variants**: Both RMSNorm-based and DyT-based QK normalization properly implemented.
- **Numerical stability**: Minimum floors for alpha (`_MIN_ALPHA = 1e-4`) and p (`_MIN_P = 1e-3`) prevent degenerate behavior.
- **Gradient correctness**: All custom autograd functions have verified backward implementations matching forward computations.

## Verdict

**No action required.** The codebase is numerically sound with proper gradient flow, defensive programming, and well-designed normalization ablations.
