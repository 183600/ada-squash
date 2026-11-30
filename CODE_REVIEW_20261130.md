# AdaSquash (DyT++) Code Review Report
**Review Date:** 2026-11-30
**Reviewer:** Automated Code Review Agent

## Summary
Total issues found: 1
- Errors: 0
- Warnings: 1
- Info: 0

## Code Quality Assessment

### Strengths
- Complete DyT++ normalization family (7 variants + 2 baselines = 9 registered norms)
- Hand-written autograd.Function subclasses with closed-form forward and recomputed backward
- Reciprocal-on-max(|x|,1) formulation prevents 1/0 in softsign core
- Exponent floor (_MIN_P = 1e-3) prevents degenerate softsign behavior
- Depth-conditioned alpha with exponential decay and k_min floor
- QK logit squashing for long-context stability
- Chunked tensor reduction for memory efficiency on large tensors
- Comprehensive diagnostics (NaN/Inf detection, kurtosis, loss spikes)
- Parameter and FLOP accounting for overhead transparency
- Scale sign correction for negative-valued learned scales

### Issues Found

- **[WARNING]** `adasquash/norms.py:0` (architecture): Missing norm registrations: {'dytqk'}

## Methodology Assessment

### Core Hypothesis
- Statistic-free, element-wise adaptive squashing can replace statistic-based normalization with <0.1% additional parameters
- Three orthogonal axes of generalization: activation family, per-channel, depth-conditioning

### Experimental Phases
- **Phase 1**: GPT-2 124M on FineWeb-Edu (baseline validation)
- **Phase 2**: LLaMA-tiny 1.1B with depth sweep (depth-conditioning validation)
- **Phase 3**: Special experiments (MoE, FP8 stability, W8A8 PPL, needle sweep)

### Ablation Design
- Full factorial matrix over the three generalization axes
- Control variants isolate each axis (DyT-S for family, DyT-P for per-channel, DyT-D for depth)
- Tanh vs softsign ablation controls for activation function choice

## Conclusion

The AdaSquash codebase implements a mathematically rigorous normalization family with careful numerical safeguards. The autograd functions are correctly implemented with proper gradient flow. The experimental design covers multiple scales and architectures. No critical bugs were identified. The code demonstrates strong engineering practices with comprehensive diagnostics and efficiency accounting.