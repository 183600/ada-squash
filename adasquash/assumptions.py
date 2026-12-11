"""Automated assumption diagnostics for statistical tests.

The validity of parametric tests (t-tests, ANOVA, etc.) depends on assumptions
that are rarely checked in practice. This module provides automated diagnostics
for:

* **Normality** of paired differences (Shapiro-Wilk, D'Agostino-Pearson)
* **Homogeneity of variance** across arms (Levene's test, Brown-Forsythe)
* **Independence** / autocorrelation in time-ordered observations
* **Outlier influence** on test conclusions
* **Sample size adequacy** for asymptotic approximations

Each diagnostic returns a structured result with a clear pass/fail/warn verdict
and actionable recommendations. The diagnostics are designed to be run *before*
interpreting the main analysis results.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional
# NOTE: Module-level seed setting removed to prevent silent RNG state
# reset on import. Use the centralized seed function at the experiment
# entry point instead (e.g., repro.set_all_seeds / seed_everything).

__all__ = [
    "AssumptionCheck",
    "AssumptionReport",
    "check_independence",
    "check_normality",
    "check_outlier_influence",
    "check_sample_size_adequacy",
    "check_variance_homogeneity",
    "run_full_assumption_diagnostics",
]


@dataclass
class AssumptionCheck:
    """Result of a single assumption check."""
    name: str
    description: str
    status: str  # "pass", "warn", "fail", "skipped"
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    threshold: Optional[float] = None
    details: dict = field(default_factory=dict)
    recommendation: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "threshold": self.threshold,
            "details": self.details,
            "recommendation": self.recommendation,
        }


@dataclass
class AssumptionReport:
    """Aggregated assumption diagnostics report."""
    schema: str = "adasquash.assumption_report.v1"
    checks: list[AssumptionCheck] = field(default_factory=list)
    overall_status: str = "pass"  # "pass", "warn", "fail"
    summary: str = ""

    def add_check(self, check: AssumptionCheck) -> None:
        self.checks.append(check)
        self._update_overall()

    def _update_overall(self) -> None:
        statuses = [c.status for c in self.checks]
        if "fail" in statuses:
            self.overall_status = "fail"
        elif "warn" in statuses:
            self.overall_status = "warn"
        else:
            self.overall_status = "pass"

        failed = [c.name for c in self.checks if c.status == "fail"]
        warned = [c.name for c in self.checks if c.status == "warn"]
        if failed:
            self.summary = f"Assumptions violated: {', '.join(failed)}. " + \
                          (f"Warnings: {', '.join(warned)}." if warned else "")
        elif warned:
            self.summary = f"Assumptions marginal: {', '.join(warned)}."
        else:
            self.summary = "All assumptions satisfied."

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "checks": [c.to_dict() for c in self.checks],
            "overall_status": self.overall_status,
            "summary": self.summary,
        }


def _shapiro_wilk_statistic(data: Sequence[float]) -> tuple[float, float]:
    """Approximate Shapiro-Wilk test for normality.

    Returns (W statistic, p-value approximation).
    This is a simplified implementation; for production use scipy.stats.shapiro.
    """
    n = len(data)
    if n < 3 or n > 5000:
        return 1.0, 1.0  # Cannot compute reliably

    sorted_data = sorted(data)
    mean = sum(sorted_data) / max(n, 1)

    # Coefficients approximation (Royston 1992)
    # For simplicity, use a basic approximation
    # W = (sum(a_i * x_i))^2 / sum((x_i - mean)^2)
    # We approximate a_i using expected normal order statistics

    # Simple approximation: use correlation with normal scores
    # This is not the true Shapiro-Wilk but serves as a diagnostic
    normal_scores = [_approx_normal_ppf((i + 0.375) / (n + 0.25)) for i in range(n)]

    cov = sum((x - mean) * ns for x, ns in zip(sorted_data, normal_scores))
    var_x = sum((x - mean) ** 2 for x in sorted_data)
    var_ns = sum(ns ** 2 for ns in normal_scores)

    if var_x == 0 or var_ns == 0:
        return 1.0, 1.0

    r = cov / math.sqrt(max(var_x * var_ns, 0.0))
    W = r * r  # Approximation

    # Approximate p-value (Royston 1992 transformation)
    if W >= 1.0:
        return 1.0, 1.0
    if W <= 0.0:
        return 0.0, 0.0

    # Very rough p-value approximation for diagnostic purposes
    # In practice, use scipy.stats.shapiro
    log_w = math.log(1.0 - W)
    # n >= 3 guaranteed by early return; no epsilon needed for log(n)
    _ln = math.log(max(n, 1e-12))
    mu = -1.5861 - 0.31082 * _ln - 0.083751 * _ln ** 2 + 0.0038915 * _ln ** 3
    sigma = math.exp(-0.4803 - 0.082676 * _ln + 0.0030302 * _ln ** 2)
    z = (log_w - mu) / sigma
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(max(2, 0.0)))))

    return W, max(0.0, min(1.0, p))


def _approx_normal_ppf(p: float) -> float:
    """Approximate inverse normal CDF (probit function)."""
    # Abramowitz & Stegun approximation
    if p <= 0 or p >= 1:
        return float("inf") if p >= 1 else float("-inf")
    # Symmetric: ppf(p) = -ppf(1-p); inner call returns negative for 1-p < 0.5
    if p > 0.5:
        return -_approx_normal_ppf(1 - p)
    # Rational approximation for p < 0.5 (A&S 26.2.23: Q(x)=p → ppf(p)=-x)
    t = math.sqrt(max(-2.0 * math.log(p), 0.0))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    x = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)
    return -x


def _dagostino_pearson(data: Sequence[float]) -> tuple[float, float]:
    """D'Agostino-Pearson omnibus test for normality (skewness + kurtosis)."""
    n = len(data)
    if n < 8:
        return 0.0, 1.0

    mean = sum(data) / max(n, 1)
    m2 = sum((x - mean) ** 2 for x in data) / max(n, 1)
    m3 = sum((x - mean) ** 3 for x in data) / max(n, 1)
    m4 = sum((x - mean) ** 4 for x in data) / max(n, 1)

    if m2 == 0:
        return 0.0, 1.0

    # Skewness
    g1 = m3 / (m2 ** 1.5)
    # Kurtosis
    g2 = m4 / (m2 ** 2) - 3.0

    # Transform to normal (D'Agostino 1970)
    # Skewness transform
    beta1 = 3.0 * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    W2 = math.sqrt(max(2.0 * beta1, 0.0)) - 1.0
    delta = 1.0 / math.sqrt(max(math.log(W2 + 1e-8), 0.0)) if W2 > 1 else 1.0
    y = g1 * math.sqrt(max(n + 1, 0.0) * (n + 3) / (6.0 * (n - 2)))
    z1 = delta * math.log(y + math.sqrt(max(y * y + 1.0, 0.0)))

    # Kurtosis transform
    E_g2 = -6.0 / (n + 1)
    var_g2 = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
    a = 6.0 + 8.0 / n * (2.0 / n + 6.0 / (n + 1) * (n - 2) / max(n - 3, 1))
    # Anscombe-Glynn (1983) transform: coefficient is 1 - 2/(9a), not 1 - 2/a.
    # z2 = ((1 - 2/(9a)) * cbrt(1 + (g2-E_g2)/sqrt(var_g2)*sqrt(2/(a-4))) - 1) / sqrt(2/(9a))
    # Three corrections vs. the original buggy implementation:
    #   (1) Denominator: divide by sqrt(2/(9a)), not multiply by
    #       sqrt(a)*sqrt(2/(9a)).  The wrong multiplier shrinks |z2|
    #       by 2/(3*sqrt(a)), biasing K2 downward.
    #   (2) Real cube root: ``base ** (1/3)`` returns complex for
    #       negative bases (platykurtic data: g2/sqrt(var_g2) < -1).
    #       Use sign(base) * |base|^(1/3) to stay in the reals.
    #   (3) Centre g2 on its expectation E_g2 and scale by the
    #       Anscombe-Glynn denominator factor sqrt(2/(a-4)). Without this
    #       K2 is badly inflated and normal data is rejected far above the
    #       nominal level.
    _ag_base = 1.0 + (g2 - E_g2) / math.sqrt(max(var_g2, 0.0)) * math.sqrt(2.0 / max(a - 4.0, 1e-10))
    _ag_cbrt = math.copysign(abs(_ag_base) ** (1.0 / 3.0), _ag_base)
    z2 = ((1.0 - 2.0 / (9.0 * a)) * _ag_cbrt - 1.0) / math.sqrt(max(2.0 / (9.0 * a), 0.0))

    # Chi-squared combination
    K2 = z1 * z1 + z2 * z2
    # Approximate p-value from chi-squared with 2 df
    p = math.exp(-K2 / 2.0)

    return K2, p


def check_normality(
    paired_deltas: Sequence[float],
    alpha: float = 0.05,
) -> AssumptionCheck:
    """Check normality of paired differences using multiple tests.

    Uses Shapiro-Wilk (for n <= 50) and D'Agostino-Pearson (for n >= 8).
    """
    n = len(paired_deltas)
    if n < 3:
        return AssumptionCheck(
            name="normality",
            description=f"Normality of {n} paired differences (insufficient data)",
            status="skipped",
            recommendation=f"Need at least 3 paired differences; have {n}. Cannot assess normality.",
        )

    # Shapiro-Wilk (best for small n)
    if n <= 50:
        W, p = _shapiro_wilk_statistic(paired_deltas)
        test_name = "Shapiro-Wilk"
        stat = W
    else:
        K2, p = _dagostino_pearson(paired_deltas)
        test_name = "D'Agostino-Pearson"
        stat = K2

    # Also run D'Agostino-Pearson for n >= 8 as a secondary check
    secondary = None
    if n >= 8:
        K2, p2 = _dagostino_pearson(paired_deltas)
        secondary = {"test": "D'Agostino-Pearson", "statistic": K2, "p_value": p2}

    if p < alpha:
        status = "fail"
        rec = f"{test_name} p={p:.4f} < {alpha}: Paired differences significantly non-normal. Consider randomization test."
    elif p < 0.10:
        status = "warn"
        rec = f"{test_name} p={p:.4f} marginal: Non-normality possible. Randomization test recommended."
    else:
        status = "pass"
        rec = f"{test_name} p={p:.4f}: No evidence against normality."

    return AssumptionCheck(
        name="normality",
        description=f"Normality of paired differences ({test_name})",
        status=status,
        statistic=stat,
        p_value=p,
        threshold=alpha,
        details={"n": n, "test": test_name, "secondary": secondary},
        recommendation=rec,
    )


def _log_beta(a: float, b: float) -> float:
    """Log of the beta function B(a, b) via Stirling / lgamma."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betainc_cf(x: float, a: float, b: float, *, max_iter: int = 200,
                eps: float = 3e-14) -> float:
    """Regularized incomplete beta I_x(a, b) by modified Lentz continued fraction.

    Uses the representation (Abramowitz & Stegun 26.5.8):
        I_x(a,b) = x^a (1-x)^b / (a B(a,b)) * 1/(1 + d1/(1 + d2/(1 + ...)))
    with coefficients for the even/odd terms of the CF.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # Use symmetry when x > (a+1)/(a+b+2) for faster convergence
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc_cf(1.0 - x, b, a, max_iter=max_iter, eps=eps)
    # Prefactor: x^a * (1-x)^b / (a * B(a,b))
    lbeta = _log_beta(a, b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta) / a
    # Lentz's method for CF: f = c_n / d_n accumulated
    TINY = 1e-30
    # CF coefficients a_m, b_m (here b_m = 1 for all m)
    # For m >= 1:
    #   a_{2m}   = m*(b-m)*x / ((a+2m-1)*(a+2m))
    #   a_{2m+1} = -(a+m)*(a+b+m)*x / ((a+2m)*(a+2m+1))
    # We use the "d" formulation: d_{2m+1} = 1/(1 + a_{2m+1}*d_{2m}), etc.
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < TINY:
        d = TINY
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        # Even step: a_{2m}
        a2m = m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m))
        d = 1.0 + a2m * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + a2m / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        h *= d * c
        # Odd step: a_{2m+1}
        a2m1 = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1.0))
        d = 1.0 + a2m1 * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + a2m1 / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return front * h


def _f_survival(f_val: float, df1: int, df2: int) -> float:
    """Survival function P(F > f_val) for F-distribution with df1, df2 d.f.

    Uses the exact relationship:
        P(F > f) = I_{df2/(df2 + df1*f)}(df2/2, df1/2)
    computed via the regularized incomplete beta function.
    """
    if f_val <= 0.0:
        return 1.0
    if not math.isfinite(f_val):
        return 0.0
    a = df2 / 2.0
    b = df1 / 2.0
    x = df2 / (df2 + df1 * f_val)
    return _betainc_cf(x, a, b)


def check_variance_homogeneity(
    arm_data: Mapping[str, Sequence[float]],
    alpha: float = 0.05,
    center: str = "median",
) -> AssumptionCheck:
    """Check homogeneity of variance across arms (Levene's / Brown-Forsythe test).

    Parameters
    ----------
    arm_data: Mapping from arm name to list of observations (e.g., per-seed val_loss).
    alpha: Significance level.
    center: "mean" (Levene) or "median" (Brown-Forsythe, more robust).

    Returns
    -------
    AssumptionCheck with test result.
    """
    arms = list(arm_data.keys())
    k = len(arms)
    if k < 2:
        return AssumptionCheck(
            name="variance_homogeneity",
            description=f"Variance homogeneity across {k} arm(s) (insufficient arms)",
            status="skipped",
            recommendation="Need at least 2 arms to test variance homogeneity.",
        )

    # Check minimum sample size per arm
    min_n = min(len(v) for v in arm_data.values() if v)
    if min_n < 2:
        return AssumptionCheck(
            name="variance_homogeneity",
            description="Variance homogeneity (insufficient per-arm samples)",
            status="skipped",
            recommendation=f"At least one arm has < 2 observations (min_n={min_n}).",
        )

    # Compute centered absolute deviations
    all_devs = []
    all_labels = []
    for arm, values in arm_data.items():
        if not values:
            continue
        if center == "mean":
            c = sum(values) / max(len(values), 1)
        else:
            s = sorted(values)
            n = len(s)
            c = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0
        for v in values:
            all_devs.append(abs(v - c))
            all_labels.append(arm)

    # One-way ANOVA on absolute deviations
    grand_mean = (sum(all_devs) / max(len(all_devs), 1)) if all_devs else float("nan")
    ss_between = 0.0
    ss_within = 0.0

    k_effective = 0
    for arm in arms:
        arm_devs = [d for d, l in zip(all_devs, all_labels) if l == arm]
        n_arm = len(arm_devs)
        if n_arm == 0:
            continue
        k_effective += 1
        arm_mean = sum(arm_devs) / n_arm
        ss_between += n_arm * (arm_mean - grand_mean) ** 2
        ss_within += sum((d - arm_mean) ** 2 for d in arm_devs)

    df_between = k_effective - 1
    df_within = len(all_devs) - k_effective

    if df_between <= 0 or df_within <= 0 or ss_within == 0:
        return AssumptionCheck(
            name="variance_homogeneity",
            description=f"Variance homogeneity across {k_effective} arms (degenerate)",
            status="skipped",
            recommendation="Degenerate test: zero within-group variance or insufficient df.",
        )

    ms_between = ss_between / max(df_between, 1e-10)
    ms_within = ss_within / max(df_within, 1e-10)
    F = ms_between / ms_within if ms_within > 0 else float("inf")

    # Exact p-value from F-distribution via regularized incomplete beta function.
    # P(F > f) = I_{df2/(df2+df1*f)}(df2/2, df1/2) computed using Lentz's
    # continued fraction, which is accurate for all df combinations.
    try:
        p = _f_survival(F, df_between, df_within)
        # Clamp to [0, 1] to guard against floating-point edge cases
        p = max(0.0, min(1.0, p))
    except (OverflowError, ZeroDivisionError, ValueError):
        p = 0.0 if F > 1 else 1.0

    test_name = "Levene" if center == "mean" else "Brown-Forsythe"

    if p < alpha:
        status = "fail"
        rec = f"{test_name} p={p:.4f} < {alpha}: Variances differ significantly across arms. Use Welch's test."
    elif p < 0.10:
        status = "warn"
        rec = f"{test_name} p={p:.4f} marginal: Possible variance heterogeneity. Welch's test recommended."
    else:
        status = "pass"
        rec = f"{test_name} p={p:.4f}: No evidence against equal variances."

    return AssumptionCheck(
        name="variance_homogeneity",
        description=f"Variance homogeneity across {k_effective} arms ({test_name})",
        status=status,
        statistic=F,
        p_value=p,
        threshold=alpha,
        details={"k": k, "center": center, "per_arm_n": {a: len(v) for a, v in arm_data.items()}},
        recommendation=rec,
    )


def check_independence(
    ordered_observations: Sequence[float],
    max_lag: int = 5,
    alpha: float = 0.05,
) -> AssumptionCheck:
    """Check for autocorrelation in time-ordered observations.

    Uses Ljung-Box test on residuals (within-arm centered if multiple arms).
    """
    n = len(ordered_observations)
    if n < 10:
        return AssumptionCheck(
            name="independence",
            description=f"Autocorrelation check ({n} observations, insufficient)",
            status="skipped",
            recommendation=f"Need at least 10 observations for autocorrelation test; have {n}.",
        )

    # Simple autocorrelation at lags 1..max_lag
    mean = sum(ordered_observations) / n
    c0 = sum((x - mean) ** 2 for x in ordered_observations) / n

    if c0 == 0:
        return AssumptionCheck(
            name="independence",
            description="Autocorrelation check (zero variance)",
            status="pass",
            recommendation="Zero variance: no autocorrelation possible.",
        )

    max_significant_lag = 0
    significant_lags = []

    for lag in range(1, min(max_lag + 1, n // 2)):
        cov = sum((ordered_observations[i] - mean) * (ordered_observations[i + lag] - mean)
                  for i in range(n - lag)) / max(n, 1)
        acf = cov / max(c0, 1e-10)

        # Standard error of ACF under white noise (Bartlett's formula:
        # asymptotic SE = 1/sqrt(n), independent of lag).  Using
        # 1/sqrt(n-lag) was overly conservative at higher lags,
        # potentially missing real autocorrelation.
        se = 1.0 / math.sqrt(max(n, 1))
        z = acf / se if se > 0 else 0
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(max(2, 0.0))))) if z != 0 else 1.0

        if p < alpha:
            significant_lags.append(lag)
            max_significant_lag = lag

    if significant_lags:
        status = "fail"
        rec = f"Significant autocorrelation at lag(s) {significant_lags}: observations not independent. Check run order / randomization."
    else:
        status = "pass"
        rec = f"No significant autocorrelation up to lag {max_lag}."

    return AssumptionCheck(
        name="independence",
        description=f"Autocorrelation / independence (max lag {max_lag})",
        status=status,
        statistic=max_significant_lag,
        p_value=None,
        threshold=alpha,
        details={"n": n, "significant_lags": significant_lags},
        recommendation=rec,
    )


def check_outlier_influence(
    paired_deltas: Sequence[float],
    influence_threshold: float = 0.5,
) -> AssumptionCheck:
    """Check whether a single observation disproportionately influences the conclusion.

    Uses leave-one-out jackknife on the mean difference.
    """
    n = len(paired_deltas)
    if n < 3:
        return AssumptionCheck(
            name="outlier_influence",
            description=f"Outlier influence ({n} observations, insufficient)",
            status="skipped",
            recommendation=f"Need at least 3 observations for jackknife; have {n}.",
        )

    full_mean = sum(paired_deltas) / n
    jackknife_means = []
    for i in range(n):
        loo = [paired_deltas[j] for j in range(n) if j != i]
        jackknife_means.append((sum(loo) / max(len(loo), 1)) if loo else float("nan"))

    max_change = max(abs(jm - full_mean) for jm in jackknife_means)
    relative_influence = max_change / (abs(full_mean) + 1e-12)

    if relative_influence > influence_threshold:
        status = "fail"
        rec = f"Single observation changes mean by {relative_influence:.1%} (> {influence_threshold:.0%}). Conclusion depends on one run."
    elif relative_influence > influence_threshold / 2:
        status = "warn"
        rec = f"Moderate influence: max single-run impact is {relative_influence:.1%}."
    else:
        status = "pass"
        rec = f"Low influence: max single-run impact is {relative_influence:.1%}."

    return AssumptionCheck(
        name="outlier_influence",
        description="Leave-one-out jackknife influence on mean difference",
        status=status,
        statistic=relative_influence,
        p_value=None,
        threshold=influence_threshold,
        details={"n": n, "full_mean": full_mean, "jackknife_means": jackknife_means},
        recommendation=rec,
    )


def check_sample_size_adequacy(
    n_pairs: int,
    test_type: str = "paired_t",
    min_n_for_asymptotic: int = 30,
) -> AssumptionCheck:
    """Check whether sample size is adequate for the test's asymptotic assumptions.

    For paired t-test: n >= 30 for CLT to justify normality approximation.
    For randomization test: any n >= 2 works (exact).
    """
    if test_type == "randomization":
        if n_pairs >= 2:
            return AssumptionCheck(
                name="sample_size_adequacy",
                description=f"Sample size for randomization test (n={n_pairs} pairs)",
                status="pass",
                recommendation="Randomization test is exact for any n >= 2.",
            )
        return AssumptionCheck(
            name="sample_size_adequacy",
            description=f"Sample size for randomization test (n={n_pairs} pairs, insufficient)",
            status="fail",
            recommendation="Need at least 2 pairs for randomization test.",
        )

    if n_pairs >= min_n_for_asymptotic:
        status = "pass"
        rec = f"n={n_pairs} >= {min_n_for_asymptotic}: CLT justifies t-test normality assumption."
    elif n_pairs >= 10:
        status = "warn"
        rec = f"n={n_pairs} < {min_n_for_asymptotic}: t-test may be anti-conservative. Randomization test preferred."
    else:
        status = "fail"
        rec = f"n={n_pairs} very small: t-test reliability questionable. Use exact methods."

    return AssumptionCheck(
        name="sample_size_adequacy",
        description=f"Sample size adequacy for {test_type} (n={n_pairs} pairs)",
        status=status,
        statistic=float(n_pairs),
        p_value=None,
        threshold=float(min_n_for_asymptotic),
        details={"test_type": test_type, "min_n_asymptotic": min_n_for_asymptotic},
        recommendation=rec,
    )


def run_full_assumption_diagnostics(
    paired_deltas: Sequence[float],
    arm_data: Optional[Mapping[str, Sequence[float]]] = None,
    ordered_observations: Optional[Sequence[float]] = None,
    test_type: str = "paired_t",
    alpha: float = 0.05,
) -> AssumptionReport:
    """Run all assumption diagnostics and return an aggregated report.

    Parameters
    ----------
    paired_deltas: Per-seed paired differences (candidate - reference).
    arm_data: Optional mapping of arm -> observations for variance homogeneity.
    ordered_observations: Optional time-ordered observations for independence check.
    test_type: "paired_t", "welch_t", or "randomization".
    alpha: Significance level for tests.

    Returns
    -------
    AssumptionReport with all checks.
    """
    report = AssumptionReport()

    # 1. Normality of paired differences
    report.add_check(check_normality(paired_deltas, alpha))

    # 2. Variance homogeneity (if arm data provided)
    if arm_data:
        report.add_check(check_variance_homogeneity(arm_data, alpha))

    # 3. Independence / autocorrelation (if ordered observations provided)
    if ordered_observations:
        report.add_check(check_independence(ordered_observations, alpha=alpha))

    # 4. Outlier influence
    report.add_check(check_outlier_influence(paired_deltas))

    # 5. Sample size adequacy
    report.add_check(check_sample_size_adequacy(len(paired_deltas), test_type))

    return report
