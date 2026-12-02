# Code Review Report - ada-squash

**Time:** 2026-12-02 20:11 CST
**Reviewer:** AST-based deep analysis (false-positive filtered)

## Summary

| Category | Count |
|---|---|
| Real bugs / numerical issues | 68 |
| Methodology concerns | 0 |
| Code quality (low) | 0 |
| **Total actionable** | **68** |

## Bugs Found

### 1. 🟡 [MEDIUM] python-bug

**File:** `adasquash/costing.py:399`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 2. 🟡 [MEDIUM] python-bug

**File:** `adasquash/costing.py:359`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 3. 🟡 [MEDIUM] python-bug

**File:** `adasquash/costing.py:403`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 4. 🟡 [MEDIUM] python-bug

**File:** `adasquash/decision.py:168`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 5. 🟡 [MEDIUM] python-bug

**File:** `adasquash/decision.py:206`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 6. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2733`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 7. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2749`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 8. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:3095`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 9. 🟡 [MEDIUM] potential-bug

**File:** `adasquash/design.py:582`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 10. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2736`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 11. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2753`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 12. 🟡 [MEDIUM] potential-bug

**File:** `adasquash/design.py:985`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 13. 🟡 [MEDIUM] potential-bug

**File:** `adasquash/design.py:988`

**Issue:** Division by len() result - potential ZeroDivisionError if empty

**Suggested fix:** Add zero-check before division: `if len(x) > 0:`

---

### 14. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2569`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 15. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2577`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 16. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2663`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 17. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2686`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 18. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2671`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 19. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2691`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 20. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2523`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 21. 🟡 [MEDIUM] python-bug

**File:** `adasquash/design.py:2529`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 22. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:972`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 23. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1166`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 24. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:936`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 25. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:937`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 26. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:993`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 27. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:997`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 28. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:998`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 29. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1035`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 30. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1054`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 31. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1220`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 32. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1238`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 33. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1239`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 34. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1240`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 35. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:938`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 36. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:939`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 37. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:940`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 38. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:941`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 39. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:942`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 40. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:943`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 41. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:947`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 42. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:948`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 43. 🟡 [MEDIUM] python-bug

**File:** `adasquash/diagnostics.py:1012`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 44. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:573`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 45. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:479`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 46. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:561`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 47. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:592`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 48. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:350`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 49. 🟡 [MEDIUM] python-bug

**File:** `adasquash/efficiency.py:351`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 50. 🟡 [MEDIUM] python-bug

**File:** `adasquash/metrics_meta.py:226`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 51. 🟡 [MEDIUM] python-bug

**File:** `adasquash/metrics_meta.py:1118`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 52. 🟡 [MEDIUM] python-bug

**File:** `adasquash/metrics_meta.py:1135`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 53. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:160`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 54. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:392`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 55. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:398`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 56. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:517`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 57. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:395`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 58. 🟡 [MEDIUM] python-bug

**File:** `adasquash/provenance.py:408`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 59. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/analysis.py:369`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 60. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/analysis.py:751`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 61. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/analysis.py:759`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 62. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/analysis.py:824`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 63. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/baselines.py:722`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 64. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/baselines.py:380`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 65. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/cli.py:529`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 66. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/common.py:223`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 67. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/common.py:236`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 68. 🟡 [MEDIUM] python-bug

**File:** `adasquash/ablation/common.py:226`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

