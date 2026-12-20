"""Cluster-aware bootstrap, LLM-judge error propagation, paired bias tests,
power analysis, and canary contamination checks for peer-review benchmarks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Verdict = Literal["a_better", "b_better", "cannot_tell"]


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    alpha: float = 0.05

    @property
    def width(self) -> float:
        return self.upper - self.lower


@dataclass(frozen=True)
class JudgeCalibration:
    """Blinded expert calibration counts for a binary automated judge."""

    tp: int
    fn: int
    tn: int
    fp: int

    def __post_init__(self) -> None:
        for name, val in (("tp", self.tp), ("fn", self.fn), ("tn", self.tn), ("fp", self.fp)):
            if isinstance(val, bool) or val < 0:
                raise ValueError(f"JudgeCalibration.{name} must be a non-negative integer")

    @property
    def sensitivity(self) -> float:
        denom = self.tp + self.fn
        if denom == 0:
            raise ValueError("calibration set has zero positive examples")
        return self.tp / denom

    @property
    def specificity(self) -> float:
        denom = self.tn + self.fp
        if denom == 0:
            raise ValueError("calibration set has zero negative examples")
        return self.tn / denom

    @property
    def youden_j(self) -> float:
        return self.sensitivity + self.specificity - 1.0


@dataclass(frozen=True)
class CalibratedScore:
    raw_rate: float
    corrected_rate: float
    ci: ConfidenceInterval
    judge_sensitivity: float
    judge_specificity: float


@dataclass(frozen=True)
class PairedComparison:
    mean_diff: float
    ci: ConfidenceInterval
    p_value_two_sided: float
    verdict: Verdict
    n_clusters: int


@dataclass(frozen=True)
class ContaminationReport:
    n_cases: int
    flagged_case_ids: list[str]
    leak_rate: float


def rogan_gladen_correct(raw_rate: float, sensitivity: float, specificity: float) -> float:
    """Bias-correct an imperfect judge's positive rate via Rogan-Gladen (1978)."""
    for name, val in (
        ("raw_rate", raw_rate),
        ("sensitivity", sensitivity),
        ("specificity", specificity),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1], got {val!r}")
    denom = sensitivity + specificity - 1.0
    if denom <= 1e-6:
        raise ValueError(
            f"judge is no better than random (sensitivity + specificity - 1 = {denom:.4f})"
        )
    corrected = (raw_rate + specificity - 1.0) / denom
    return float(min(1.0, max(0.0, corrected)))


def naive_iid_bootstrap_ci(
    values: NDArray[np.float64],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> ConfidenceInterval:
    """Observation-level i.i.d. percentile bootstrap (undercovers under clustering)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("values must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")
    if n_boot < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("requires n_boot >= 1 and alpha in (0, 1)")
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ConfidenceInterval(estimate=float(arr.mean()), lower=float(lo), upper=float(hi), alpha=alpha)


def cluster_bootstrap_ci(
    values: NDArray[np.float64],
    cluster_ids: NDArray[np.int64],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> ConfidenceInterval:
    """Manuscript-level cluster bootstrap preserving intra-manuscript correlation."""
    arr = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(cluster_ids, dtype=np.int64)
    if arr.ndim != 1 or clusters.ndim != 1 or len(arr) != len(clusters):
        raise ValueError("values and cluster_ids must be 1D arrays of equal length")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")
    if n_boot < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("requires n_boot >= 1 and alpha in (0, 1)")
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    if n_clusters < 2:
        raise ValueError("cluster bootstrap requires at least 2 independent clusters")

    # Pre-aggregate sum and count per cluster for O(n_boot * n_clusters) speed.
    cluster_sums = np.empty(n_clusters, dtype=np.float64)
    cluster_counts = np.empty(n_clusters, dtype=np.float64)
    for i, cid in enumerate(unique_clusters):
        mask = clusters == cid
        cluster_sums[i] = float(arr[mask].sum())
        cluster_counts[i] = float(mask.sum())

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = cluster_sums[draw].sum(axis=1) / cluster_counts[draw].sum(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ConfidenceInterval(estimate=float(arr.mean()), lower=float(lo), upper=float(hi), alpha=alpha)


def calibrated_judge_score(
    judge_decisions: NDArray[np.float64],
    cluster_ids: NDArray[np.int64],
    calibration: JudgeCalibration,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> CalibratedScore:
    """Estimate true positive rate with Rogan-Gladen correction and joint bootstrap
    uncertainty propagation over both clustered test manuscripts and calibration labels.
    """
    arr = np.asarray(judge_decisions, dtype=np.float64)
    clusters = np.asarray(cluster_ids, dtype=np.int64)
    if arr.ndim != 1 or clusters.ndim != 1 or len(arr) != len(clusters):
        raise ValueError("judge_decisions and cluster_ids must be 1D arrays of equal length")
    if not np.all(np.isfinite(arr)):
        raise ValueError("judge_decisions must be finite")
    if n_boot < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("requires n_boot >= 1 and alpha in (0, 1)")
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    if n_clusters < 2:
        raise ValueError("requires at least 2 clusters")

    cluster_sums = np.empty(n_clusters, dtype=np.float64)
    cluster_counts = np.empty(n_clusters, dtype=np.float64)
    for i, cid in enumerate(unique_clusters):
        mask = clusters == cid
        cluster_sums[i] = float(arr[mask].sum())
        cluster_counts[i] = float(mask.sum())

    n_pos = calibration.tp + calibration.fn
    n_neg = calibration.tn + calibration.fp
    q1_hat = calibration.sensitivity
    q0_hat = calibration.specificity
    raw_hat = float(arr.mean())
    corr_hat = rogan_gladen_correct(raw_hat, q1_hat, q0_hat)

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    raw_boot = cluster_sums[draw].sum(axis=1) / cluster_counts[draw].sum(axis=1)
    q1_boot = rng.binomial(n_pos, q1_hat, size=n_boot) / n_pos
    q0_boot = rng.binomial(n_neg, q0_hat, size=n_boot) / n_neg

    denom = np.maximum(q1_boot + q0_boot - 1.0, 0.05)
    corr_boot = np.clip((raw_boot + q0_boot - 1.0) / denom, 0.0, 1.0)
    lo, hi = np.quantile(corr_boot, [alpha / 2.0, 1.0 - alpha / 2.0])

    return CalibratedScore(
        raw_rate=raw_hat,
        corrected_rate=corr_hat,
        ci=ConfidenceInterval(estimate=corr_hat, lower=float(lo), upper=float(hi), alpha=alpha),
        judge_sensitivity=q1_hat,
        judge_specificity=q0_hat,
    )


def paired_cluster_comparison(
    scores_a: NDArray[np.float64],
    scores_b: NDArray[np.float64],
    cluster_ids: NDArray[np.int64],
    calibration: JudgeCalibration | None = None,
    n_boot: int = 2000,
    n_perm: int = 4000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> PairedComparison:
    """Compare two review systems on identical paired manuscripts using cluster-level
    resampling, optional judge-error propagation, and a two-sided paired sign-flip test.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    clusters = np.asarray(cluster_ids, dtype=np.int64)
    if not (len(a) == len(b) == len(clusters)):
        raise ValueError("scores_a, scores_b, and cluster_ids must have equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores_a and scores_b must be finite")
    if n_boot < 1 or n_perm < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("requires n_boot >= 1, n_perm >= 1, and alpha in (0, 1)")

    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    if n_clusters < 2:
        raise ValueError("paired cluster comparison requires at least 2 independent clusters")
    diff_per_cluster = np.empty(n_clusters, dtype=np.float64)
    a_per_cluster = np.empty(n_clusters, dtype=np.float64)
    b_per_cluster = np.empty(n_clusters, dtype=np.float64)
    for i, cid in enumerate(unique_clusters):
        mask = clusters == cid
        a_per_cluster[i] = float(a[mask].mean())
        b_per_cluster[i] = float(b[mask].mean())
        diff_per_cluster[i] = a_per_cluster[i] - b_per_cluster[i]

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    if calibration is None:
        point = float(diff_per_cluster.mean())
        boot_diffs = diff_per_cluster[draw].mean(axis=1)
    else:
        n_pos = calibration.tp + calibration.fn
        n_neg = calibration.tn + calibration.fp
        q1_hat, q0_hat = calibration.sensitivity, calibration.specificity
        point = rogan_gladen_correct(float(a_per_cluster.mean()), q1_hat, q0_hat) - (
            rogan_gladen_correct(float(b_per_cluster.mean()), q1_hat, q0_hat)
        )
        a_boot = a_per_cluster[draw].mean(axis=1)
        b_boot = b_per_cluster[draw].mean(axis=1)
        q1_b = rng.binomial(n_pos, q1_hat, size=n_boot) / n_pos
        q0_b = rng.binomial(n_neg, q0_hat, size=n_boot) / n_neg
        denom = np.maximum(q1_b + q0_b - 1.0, 0.05)
        boot_diffs = np.clip((a_boot + q0_b - 1.0) / denom, 0.0, 1.0) - np.clip(
            (b_boot + q0_b - 1.0) / denom, 0.0, 1.0
        )

    lo, hi = np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])

    # Exact paired cluster sign-flip randomization test for H0: E[A - B] = 0.
    obs_abs = abs(float(diff_per_cluster.mean()))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_clusters))
    perm_means = np.abs((signs * diff_per_cluster[None, :]).mean(axis=1))
    p_val = float((np.sum(perm_means >= obs_abs - 1e-12) + 1) / (n_perm + 1))

    if lo > 0.0:
        verdict: Verdict = "a_better"
    elif hi < 0.0:
        verdict = "b_better"
    else:
        verdict = "cannot_tell"

    return PairedComparison(
        mean_diff=point,
        ci=ConfidenceInterval(estimate=point, lower=float(lo), upper=float(hi), alpha=alpha),
        p_value_two_sided=p_val,
        verdict=verdict,
        n_clusters=n_clusters,
    )


def required_manuscripts_for_power(
    delta: float,
    sd_paired_cluster: float,
    variants_per_manuscript: int = 1,
    icc: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Minimum number of independent manuscripts M needed to detect paired effect `delta`
    accounting for cluster design effect DEFF = 1 + (V - 1) * icc.
    """
    if delta <= 0.0 or sd_paired_cluster <= 0.0:
        raise ValueError("delta and sd_paired_cluster must be positive")
    if isinstance(variants_per_manuscript, bool) or variants_per_manuscript < 1:
        raise ValueError("variants_per_manuscript must be an integer >= 1")
    if not (0.0 <= icc <= 1.0):
        raise ValueError("icc must lie in [0, 1]")
    # Standard normal quantiles for two-sided alpha=0.05 and power=0.80/0.90.
    z_alpha = _inv_norm_approx(1.0 - alpha / 2.0)
    z_beta = _inv_norm_approx(power)
    deff = 1.0 + (variants_per_manuscript - 1) * icc
    n_obs = ((z_alpha + z_beta) * sd_paired_cluster / delta) ** 2 * deff
    return max(2, math.ceil(n_obs / variants_per_manuscript))


def _inv_norm_approx(p: float) -> float:
    """Acklam rational approximation to the standard normal quantile function."""
    if not (0.0 < p < 1.0):
        raise ValueError("probability must lie in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def audit_contamination(
    case_outputs: dict[str, str],
    private_canaries: dict[str, list[str]],
) -> ContaminationReport:
    """Flag test cases whose model output leaks private canary strings or hidden rubric keys."""
    flagged: list[str] = []
    for cid, text in case_outputs.items():
        lowered = text.lower()
        canaries = [t.strip().lower() for t in private_canaries.get(cid, []) if t.strip()]
        if any(token in lowered for token in canaries):
            flagged.append(cid)
    n = len(case_outputs)
    return ContaminationReport(
        n_cases=n,
        flagged_case_ids=sorted(flagged),
        leak_rate=len(flagged) / n if n > 0 else 0.0,
    )
