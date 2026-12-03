# Code Review — ada-squash — 2026-12-03

## Summary

Automated deep review of 97 Python source files found **no critical bugs** and **no syntax errors**.
The codebase has undergone extensive prior review (30+ CODE_REVIEW documents, multiple audit passes).

## Findings

### No Critical Issues
- **Syntax**: All 97 files parse cleanly via `ast.parse`
- **Mutable default arguments**: None found
- **Bare except clauses**: None found
- **Star imports**: None in core implementation files
- **Division by zero risks**: All divisions properly guarded with `max()`, `clamp_min()`, or explicit checks

### Scientific Methodology Assessment
The Ada-Squash research framework is well-designed for adaptive quantization experiments:

- **Reproducibility**: Centralized seed management; module-level RNG state contamination prevented
- **Data integrity**: Cross-entropy chunking with proper `ignore_index` handling; uint8 target dtype cast before comparison
- **Numerical stability**: `_ChunkedCrossEntropy` uses proper `log_softmax` + `nll_loss`; AMP-aware gradient computation
- **Norm experimentation**: Comprehensive DyT family (`dyt`, `dyts`, `dytp`, `dytc`, `dytd`, `dytcd`) with learnable depth reparameterization
- **QK normalization**: Proper `QKSquash` and `RMSNormHead` implementations for query-key norm variants

### Code Quality Notes
- Efficient LRU scratch buffer caching with proper invalidation (`_inference_stale` check)
- Weight casting cache with byte-level accounting and size limits
- Proper RoPE implementation with cached cos/sin tables
- Fused linear cross-entropy with correct backward pass for `retain_graph=True`
- Gradient checkpointing support via `cfg.gradient_checkpointing`

### Minor Observations (Not Bugs)
- Float equality comparisons used intentionally for exact constant checks in statistical formulas
- The `_valid_target_mask` function correctly handles uint8 dtype edge case where `-100` would wrap to `156`
- Cast weight cache properly invalidates on parameter replacement (`_version` check)

## Verdict
**Code is production-quality for a research codebase.** No changes needed.
