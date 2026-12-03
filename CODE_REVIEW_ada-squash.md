# Code Review Report: ada-squash

**Date:** 2026-12-03 19:00 CST
**Files Reviewed:** 97
**Total Findings:** 149

## Summary

| Severity | Count |
|----------|-------|
| High | 28 |
| Medium | 88 |
| Low | 33 |

## Findings

### 1. [HIGH] gradient — diagnostics.py:1283

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1283  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 2. [HIGH] gradient — test_norms.py:341

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 341  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 3. [HIGH] gradient — test_norms.py:345

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 345  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 4. [HIGH] gradient — test_norms.py:342

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 342  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 5. [HIGH] numerical — metrics_stats.py:1277

**File:** `/root/userdata/workspace/ada-squash/adasquash/metrics_stats.py`  
**Line:** 1277  
**Description:** log() call without zero-protection: - 0.5 * math.log(df / 2.0)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 6. [HIGH] numerical — metrics_stats.py:1277

**File:** `/root/userdata/workspace/ada-squash/adasquash/metrics_stats.py`  
**Line:** 1277  
**Description:** log() call without zero-protection: - 0.5 * math.log(df / 2.0)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 7. [HIGH] numerical — norms.py:46

**File:** `/root/userdata/workspace/ada-squash/adasquash/norms.py`  
**Line:** 46  
**Description:** log() call without zero-protection: v = math.log(torch.finfo(dtype).tiny)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 8. [HIGH] numerical — norms.py:46

**File:** `/root/userdata/workspace/ada-squash/adasquash/norms.py`  
**Line:** 46  
**Description:** log() call without zero-protection: v = math.log(torch.finfo(dtype).tiny)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 9. [HIGH] numerical — baseline_simple.py:207

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 207  
**Description:** log() call without zero-protection: return float(-unigram_probs(counts, n_symbols, k)[split["y"]].log().mean())  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 10. [HIGH] numerical — baseline_simple.py:218

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 218  
**Description:** log() call without zero-protection: return float(-p.log().mean())  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 11. [HIGH] numerical — baseline_simple.py:231

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 231  
**Description:** log() call without zero-protection: return float(-p.log().mean())  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 12. [HIGH] numerical — baseline_simple.py:237

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 237  
**Description:** log() call without zero-protection: return float(-p.log().mean())  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 13. [HIGH] numerical — baseline_simple.py:258

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 258  
**Description:** log() call without zero-protection: return {"ce_nats": float(-p.log().mean()),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 14. [HIGH] numerical — baseline_simple.py:374

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 374  
**Description:** log() call without zero-protection: record["predictors"]["uniform_vocab"] = math.log(args.vocab_size)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 15. [HIGH] numerical — baseline_simple.py:374

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 374  
**Description:** log() call without zero-protection: record["predictors"]["uniform_vocab"] = math.log(args.vocab_size)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 16. [HIGH] numerical — baseline_simple.py:375

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 375  
**Description:** log() call without zero-protection: record["predictors"]["uniform_targets"] = math.log(args.n_states)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 17. [HIGH] numerical — baseline_simple.py:375

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 375  
**Description:** log() call without zero-protection: record["predictors"]["uniform_targets"] = math.log(args.n_states)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 18. [HIGH] numerical — baseline_simple.py:848

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 848  
**Description:** log() call without zero-protection: f"{math.log(args.vocab_size):.4f} nats; hypothesis: {args.hypothesis}")  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 19. [HIGH] numerical — baseline_simple.py:848

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 848  
**Description:** log() call without zero-protection: f"{math.log(args.vocab_size):.4f} nats; hypothesis: {args.hypothesis}")  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 20. [HIGH] numerical — baseline_simple.py:886

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 886  
**Description:** log() call without zero-protection: math.log(args.vocab_size),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 21. [HIGH] numerical — baseline_simple.py:886

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 886  
**Description:** log() call without zero-protection: math.log(args.vocab_size),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 22. [HIGH] runtime — _validation.py:1

**File:** `/root/userdata/workspace/ada-squash/adasquash/_validation.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 23. [HIGH] runtime — data_audit_log.py:1

**File:** `/root/userdata/workspace/ada-squash/adasquash/data_audit_log.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 24. [HIGH] runtime — efficiency.py:1

**File:** `/root/userdata/workspace/ada-squash/adasquash/efficiency.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 25. [HIGH] runtime — audit_data.py:1

**File:** `/root/userdata/workspace/ada-squash/scripts/audit_data.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 26. [HIGH] runtime — compare_arms.py:1

**File:** `/root/userdata/workspace/ada-squash/scripts/compare_arms.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 27. [HIGH] runtime — train_llama_depth_sweep.py:1

**File:** `/root/userdata/workspace/ada-squash/scripts/train_llama_depth_sweep.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 28. [HIGH] runtime — test_execution_identity.py:1

**File:** `/root/userdata/workspace/ada-squash/tests/test_execution_identity.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 29. [MEDIUM] logic — diagnostics.py:1217

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1217  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 30. [MEDIUM] logic — diagnostics.py:1283

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1283  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 31. [MEDIUM] logic — diagnostics.py:632

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 632  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 32. [MEDIUM] logic — analyze_errors.py:622

**File:** `/root/userdata/workspace/ada-squash/scripts/analyze_errors.py`  
**Line:** 622  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 33. [MEDIUM] logic — analyze_errors.py:440

**File:** `/root/userdata/workspace/ada-squash/scripts/analyze_errors.py`  
**Line:** 440  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 34. [MEDIUM] logic — sanity_overfit.py:389

**File:** `/root/userdata/workspace/ada-squash/scripts/sanity_overfit.py`  
**Line:** 389  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 35. [MEDIUM] logic — sanity_overfit.py:412

**File:** `/root/userdata/workspace/ada-squash/scripts/sanity_overfit.py`  
**Line:** 412  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 36. [MEDIUM] logic — train_moe_tiny.py:549

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 549  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 37. [MEDIUM] logic — train_moe_tiny.py:550

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 550  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 38. [MEDIUM] logic — train_moe_tiny.py:659

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 659  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 39. [MEDIUM] logic — runner.py:99

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/runner.py`  
**Line:** 99  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 40. [MEDIUM] methodology — diagnostics.py:16

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 16  
**Description:** softmax without explicit dim parameter: ids, (2) fp32 forward / softmax / division pathologies, (3) mixed-precision  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 41. [MEDIUM] methodology — diagnostics.py:602

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 602  
**Description:** softmax without explicit dim parameter: ("fp32_math", "the fp32 forward is already non-finite (log(0)/1/0/softmax overflow)"),  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 42. [MEDIUM] methodology — diagnostics.py:1018

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1018  
**Description:** softmax without explicit dim parameter: diagnosis = ("the fp32 forward is already non-finite (softmax/log/division "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 43. [MEDIUM] methodology — diagnostics.py:1024

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1024  
**Description:** softmax without explicit dim parameter: "if the named module computes log/softmax/division, check its "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 44. [MEDIUM] methodology — diagnostics.py:1117

**File:** `/root/userdata/workspace/ada-squash/adasquash/diagnostics.py`  
**Line:** 1117  
**Description:** softmax without explicit dim parameter: goes bad (log/softmax.clamp_min(1e-10)/division.clamp_min(1e-10) pathologies live there);  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 45. [MEDIUM] methodology — efficiency.py:129

**File:** `/root/userdata/workspace/ada-squash/adasquash/efficiency.py`  
**Line:** 129  
**Description:** softmax without explicit dim parameter: context matmuls: ``Q @ K^T`` and ``softmax(QK^T) @ V`` contribute  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 46. [MEDIUM] methodology — efficiency.py:212

**File:** `/root/userdata/workspace/ada-squash/adasquash/efficiency.py`  
**Line:** 212  
**Description:** softmax without explicit dim parameter: "every cell). Elementwise ops (softsign/tanh, LayerScale, softmax, "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 47. [MEDIUM] methodology — model.py:194

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 194  
**Description:** softmax without explicit dim parameter: ``log_softmax`` and ``nll_loss`` per block, and averages by valid  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 48. [MEDIUM] methodology — model.py:221

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 221  
**Description:** softmax without explicit dim parameter: Computes the gradient of the loss w.r.t. the logits using softmax  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 49. [MEDIUM] methodology — model.py:310

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 310  
**Description:** softmax without explicit dim parameter: Performs ``log_softmax`` via a GEMM in the selected accumulator dtype,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 50. [MEDIUM] methodology — model.py:321

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 321  
**Description:** softmax without explicit dim parameter: then ``log_softmax`` and ``nll_loss`` are applied in row blocks of  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 51. [MEDIUM] methodology — model.py:347

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 347  
**Description:** softmax without explicit dim parameter: torch.log_softmax(buf, -1, out=buf)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 52. [MEDIUM] methodology — model.py:351

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 351  
**Description:** softmax without explicit dim parameter: torch.log_softmax(cast, -1, dtype=acc, out=buf)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 53. [MEDIUM] methodology — model.py:428

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 428  
**Description:** softmax without explicit dim parameter: torch.softmax(buf, -1, out=buf)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 54. [MEDIUM] methodology — model.py:432

**File:** `/root/userdata/workspace/ada-squash/adasquash/model.py`  
**Line:** 432  
**Description:** softmax without explicit dim parameter: torch.softmax(cast, -1, dtype=acc, out=buf)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 55. [MEDIUM] methodology — sensitivity.py:566

**File:** `/root/userdata/workspace/ada-squash/adasquash/sensitivity.py`  
**Line:** 566  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 56. [MEDIUM] methodology — analyze_errors.py:1022

**File:** `/root/userdata/workspace/ada-squash/scripts/analyze_errors.py`  
**Line:** 1022  
**Description:** softmax without explicit dim parameter: p.add_argument("--eval-chunk", type=int, default=64, help="positions per softmax chunk")  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 57. [MEDIUM] methodology — train_moe_tiny.py:95

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 95  
**Description:** softmax without explicit dim parameter: probs = logits.softmax(-1)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 58. [MEDIUM] methodology — test_sequential_monitoring.py:148

**File:** `/root/userdata/workspace/ada-squash/tests/test_sequential_monitoring.py`  
**Line:** 148  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 59. [MEDIUM] methodology — analysis.py:870

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/analysis.py`  
**Line:** 870  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 60. [MEDIUM] methodology — analysis.py:912

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/analysis.py`  
**Line:** 912  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 61. [MEDIUM] methodology — analysis.py:914

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/analysis.py`  
**Line:** 914  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 62. [MEDIUM] numerical — assumptions.py:167

**File:** `/root/userdata/workspace/ada-squash/adasquash/assumptions.py`  
**Line:** 167  
**Description:** Potential division by zero without protection: x = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 63. [MEDIUM] numerical — assumptions.py:347

**File:** `/root/userdata/workspace/ada-squash/adasquash/assumptions.py`  
**Line:** 347  
**Description:** Potential division by zero without protection: arm_mean = sum(arm_devs) / n_arm  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 64. [MEDIUM] numerical — assumptions.py:124

**File:** `/root/userdata/workspace/ada-squash/adasquash/assumptions.py`  
**Line:** 124  
**Description:** Potential division by zero without protection: normal_scores = [_approx_normal_ppf((i + 0.375) / (n + 0.25)) for i in range(n)]  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 65. [MEDIUM] numerical — data_shift_fine.py:114

**File:** `/root/userdata/workspace/ada-squash/adasquash/data_shift_fine.py`  
**Line:** 114  
**Description:** Potential division by zero without protection: return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b) for k in keys)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 66. [MEDIUM] numerical — data_shift_fine.py:114

**File:** `/root/userdata/workspace/ada-squash/adasquash/data_shift_fine.py`  
**Line:** 114  
**Description:** Potential division by zero without protection: return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b) for k in keys)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 67. [MEDIUM] numerical — metrics_meta.py:205

**File:** `/root/userdata/workspace/ada-squash/adasquash/metrics_meta.py`  
**Line:** 205  
**Description:** Potential division by zero without protection: p_upper = (upper + 1.0) / (permutations + 1.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 68. [MEDIUM] numerical — metrics_meta.py:206

**File:** `/root/userdata/workspace/ada-squash/adasquash/metrics_meta.py`  
**Line:** 206  
**Description:** Potential division by zero without protection: minimum = 1.0 / (permutations + 1.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 69. [MEDIUM] numerical — metrics_stats.py:1027

**File:** `/root/userdata/workspace/ada-squash/adasquash/metrics_stats.py`  
**Line:** 1027  
**Description:** Potential division by zero without protection: running = min(running, min(1.0, p * m / (rank + 1)))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 70. [MEDIUM] numerical — results_analysis.py:440

**File:** `/root/userdata/workspace/ada-squash/adasquash/results_analysis.py`  
**Line:** 440  
**Description:** Potential division by zero without protection: mean = post_alpha / (post_alpha + post_beta)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 71. [MEDIUM] numerical — results_analysis.py:804

**File:** `/root/userdata/workspace/ada-squash/adasquash/results_analysis.py`  
**Line:** 804  
**Description:** Potential division by zero without protection: p = (i - 3.0/8.0) / (n + 1.0/4.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 72. [MEDIUM] numerical — results_analysis.py:804

**File:** `/root/userdata/workspace/ada-squash/adasquash/results_analysis.py`  
**Line:** 804  
**Description:** Potential division by zero without protection: p = (i - 3.0/8.0) / (n + 1.0/4.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 73. [MEDIUM] numerical — results_analysis.py:804

**File:** `/root/userdata/workspace/ada-squash/adasquash/results_analysis.py`  
**Line:** 804  
**Description:** Potential division by zero without protection: p = (i - 3.0/8.0) / (n + 1.0/4.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 74. [MEDIUM] numerical — audit_data.py:967

**File:** `/root/userdata/workspace/ada-squash/scripts/audit_data.py`  
**Line:** 967  
**Description:** Potential division by zero without protection: return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b) for k in keys)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 75. [MEDIUM] numerical — audit_data.py:967

**File:** `/root/userdata/workspace/ada-squash/scripts/audit_data.py`  
**Line:** 967  
**Description:** Potential division by zero without protection: return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b) for k in keys)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 76. [MEDIUM] numerical — baseline_simple.py:204

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 204  
**Description:** Potential division by zero without protection: return (counts["uni"] + k) / (counts["uni"].sum() + k * n_symbols)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 77. [MEDIUM] numerical — baseline_simple.py:214

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 214  
**Description:** Potential division by zero without protection: p_cond = (bi + k) / (ctx + k * n_symbols)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 78. [MEDIUM] numerical — baseline_simple.py:225

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 225  
**Description:** Potential division by zero without protection: p_bi = (bi + k) / (ctx1 + k * n_symbols)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 79. [MEDIUM] numerical — baseline_simple.py:233

**File:** `/root/userdata/workspace/ada-squash/scripts/baseline_simple.py`  
**Line:** 233  
**Description:** Potential division by zero without protection: p_tri = (tri + k) / (ctx2 + k * n_symbols)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 80. [MEDIUM] numerical — metrics_selfcheck.py:164

**File:** `/root/userdata/workspace/ada-squash/scripts/metrics_selfcheck.py`  
**Line:** 164  
**Description:** Potential division by zero without protection: close(repeated, (1.0 + 1.0 / math.log2(5)) / (1.0 + 1.0 / math.log2(3)),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 81. [MEDIUM] numerical — metrics_selfcheck.py:164

**File:** `/root/userdata/workspace/ada-squash/scripts/metrics_selfcheck.py`  
**Line:** 164  
**Description:** Potential division by zero without protection: close(repeated, (1.0 + 1.0 / math.log2(5)) / (1.0 + 1.0 / math.log2(3)),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 82. [MEDIUM] numerical — metrics_selfcheck.py:164

**File:** `/root/userdata/workspace/ada-squash/scripts/metrics_selfcheck.py`  
**Line:** 164  
**Description:** Potential division by zero without protection: close(repeated, (1.0 + 1.0 / math.log2(5)) / (1.0 + 1.0 / math.log2(3)),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 83. [MEDIUM] numerical — test_data_methodology.py:782

**File:** `/root/userdata/workspace/ada-squash/tests/test_data_methodology.py`  
**Line:** 782  
**Description:** Potential division by zero without protection: len(reworded) / (len(base) + len(reworded) + 300))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 84. [MEDIUM] security — check_fp8_stability.py:1038

**File:** `/root/userdata/workspace/ada-squash/scripts/check_fp8_stability.py`  
**Line:** 1038  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 85. [MEDIUM] security — check_w8a8_ppl.py:228

**File:** `/root/userdata/workspace/ada-squash/scripts/check_w8a8_ppl.py`  
**Line:** 228  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 86. [MEDIUM] security — check_w8a8_ppl.py:915

**File:** `/root/userdata/workspace/ada-squash/scripts/check_w8a8_ppl.py`  
**Line:** 915  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 87. [MEDIUM] security — check_w8a8_ppl.py:953

**File:** `/root/userdata/workspace/ada-squash/scripts/check_w8a8_ppl.py`  
**Line:** 953  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 88. [MEDIUM] security — eval_downstream.py:111

**File:** `/root/userdata/workspace/ada-squash/scripts/eval_downstream.py`  
**Line:** 111  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 89. [MEDIUM] security — train_gpt2.py:986

**File:** `/root/userdata/workspace/ada-squash/scripts/train_gpt2.py`  
**Line:** 986  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 90. [MEDIUM] security — train_moe_tiny.py:599

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 599  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 91. [MEDIUM] security — train_moe_tiny.py:666

**File:** `/root/userdata/workspace/ada-squash/scripts/train_moe_tiny.py`  
**Line:** 666  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 92. [MEDIUM] security — train_runtime.py:222

**File:** `/root/userdata/workspace/ada-squash/scripts/train_runtime.py`  
**Line:** 222  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 93. [MEDIUM] security — test_norms.py:364

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 364  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 94. [MEDIUM] security — test_norms.py:694

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 694  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 95. [MEDIUM] security — test_norms.py:709

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 709  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 96. [MEDIUM] security — test_norms.py:777

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 777  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 97. [MEDIUM] security — test_norms.py:811

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 811  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 98. [MEDIUM] security — test_norms.py:816

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 816  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 99. [MEDIUM] security — test_norms.py:893

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 893  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 100. [MEDIUM] security — test_norms.py:898

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 898  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 101. [MEDIUM] security — test_norms.py:1044

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1044  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 102. [MEDIUM] security — test_norms.py:1061

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1061  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 103. [MEDIUM] security — test_norms.py:1141

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1141  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 104. [MEDIUM] security — test_norms.py:1167

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1167  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 105. [MEDIUM] security — test_norms.py:1348

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1348  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 106. [MEDIUM] security — test_norms.py:1364

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1364  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 107. [MEDIUM] security — test_norms_training.py:652

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 652  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 108. [MEDIUM] security — test_norms_training.py:676

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 676  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 109. [MEDIUM] security — test_norms_training.py:741

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 741  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 110. [MEDIUM] security — test_norms_training.py:761

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 761  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 111. [MEDIUM] security — test_norms_training.py:863

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 863  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 112. [MEDIUM] security — test_norms_training.py:884

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 884  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 113. [MEDIUM] security — test_norms_training.py:949

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 949  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 114. [MEDIUM] security — test_norms_training.py:1018

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 1018  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 115. [MEDIUM] security — runner.py:133

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/runner.py`  
**Line:** 133  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 116. [MEDIUM] security — runner.py:194

**File:** `/root/userdata/workspace/ada-squash/adasquash/ablation/runner.py`  
**Line:** 194  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 117. [LOW] robustness — test_config_contracts.py:182

**File:** `/root/userdata/workspace/ada-squash/tests/test_config_contracts.py`  
**Line:** 182  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 118. [LOW] robustness — test_data_methodology.py:629

**File:** `/root/userdata/workspace/ada-squash/tests/test_data_methodology.py`  
**Line:** 629  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 119. [LOW] robustness — test_experimental_design.py:52

**File:** `/root/userdata/workspace/ada-squash/tests/test_experimental_design.py`  
**Line:** 52  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 120. [LOW] robustness — test_experimental_design.py:63

**File:** `/root/userdata/workspace/ada-squash/tests/test_experimental_design.py`  
**Line:** 63  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 121. [LOW] robustness — test_experimental_design.py:86

**File:** `/root/userdata/workspace/ada-squash/tests/test_experimental_design.py`  
**Line:** 86  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 122. [LOW] robustness — test_experimental_design.py:239

**File:** `/root/userdata/workspace/ada-squash/tests/test_experimental_design.py`  
**Line:** 239  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 123. [LOW] robustness — test_norms.py:89

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 89  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 124. [LOW] robustness — test_norms.py:185

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 185  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 125. [LOW] robustness — test_norms.py:277

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 277  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 126. [LOW] robustness — test_norms.py:291

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 291  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 127. [LOW] robustness — test_norms.py:330

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 330  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 128. [LOW] robustness — test_norms.py:784

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 784  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 129. [LOW] robustness — test_norms.py:857

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 857  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 130. [LOW] robustness — test_norms.py:1149

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms.py`  
**Line:** 1149  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 131. [LOW] robustness — test_norms_training.py:221

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 221  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 132. [LOW] robustness — test_norms_training.py:277

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 277  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 133. [LOW] robustness — test_norms_training.py:278

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 278  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 134. [LOW] robustness — test_norms_training.py:279

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 279  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 135. [LOW] robustness — test_norms_training.py:280

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 280  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 136. [LOW] robustness — test_norms_training.py:338

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 338  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 137. [LOW] robustness — test_norms_training.py:339

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 339  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 138. [LOW] robustness — test_norms_training.py:357

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 357  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 139. [LOW] robustness — test_norms_training.py:358

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 358  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 140. [LOW] robustness — test_norms_training.py:361

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 361  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 141. [LOW] robustness — test_norms_training.py:362

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 362  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 142. [LOW] robustness — test_norms_training.py:378

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 378  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 143. [LOW] robustness — test_norms_training.py:379

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 379  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 144. [LOW] robustness — test_norms_training.py:380

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 380  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 145. [LOW] robustness — test_norms_training.py:382

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 382  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 146. [LOW] robustness — test_norms_training.py:384

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 384  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 147. [LOW] robustness — test_norms_training.py:385

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 385  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 148. [LOW] robustness — test_norms_training.py:868

**File:** `/root/userdata/workspace/ada-squash/tests/test_norms_training.py`  
**Line:** 868  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 149. [LOW] robustness — test_results_analysis_advanced.py:350

**File:** `/root/userdata/workspace/ada-squash/tests/test_results_analysis_advanced.py`  
**Line:** 350  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  
