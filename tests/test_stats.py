"""Tests for cluster bootstrap coverage, judge error propagation, paired bias, and contamination."""

from __future__ import annotations

import numpy as np
import pytest

from ringtest_eval_audit import (
    JudgeCalibration,
    audit_contamination,
    calibrated_judge_score,
    cluster_bootstrap_ci,
    naive_iid_bootstrap_ci,
    paired_cluster_comparison,
    required_manuscripts_for_power,
    rogan_gladen_correct,
)


def test_cluster_bootstrap_fixes_naive_undercoverage() -> None:
    rng = np.random.default_rng(7)
    n_trials = 160
    n_manuscripts = 25
    variants = 4
    icc = 0.70
    true_mean = 0.50
    clusters = np.repeat(np.arange(n_manuscripts, dtype=np.int64), variants)

    naive_hits = 0
    cluster_hits = 0
    for t in range(n_trials):
        u = rng.normal(0.0, np.sqrt(icc), size=n_manuscripts)
        e = rng.normal(0.0, np.sqrt(1.0 - icc), size=(n_manuscripts, variants))
        y = (true_mean + u[:, None] + e).ravel()
        ci_n = naive_iid_bootstrap_ci(y, n_boot=300, seed=100 + t)
        ci_c = cluster_bootstrap_ci(y, clusters, n_boot=300, seed=100 + t)
        naive_hits += int(ci_n.lower <= true_mean <= ci_n.upper)
        cluster_hits += int(ci_c.lower <= true_mean <= ci_c.upper)

    assert cluster_hits / n_trials > naive_hits / n_trials + 0.12
    assert cluster_hits / n_trials >= 0.88


def test_rogan_gladen_unbiases_imperfect_judge() -> None:
    true_theta = 0.72
    q1 = 0.88
    q0 = 0.82
    raw = true_theta * q1 + (1.0 - true_theta) * (1.0 - q0)
    recovered = rogan_gladen_correct(raw, q1, q0)
    assert recovered == pytest.approx(true_theta, abs=1e-12)


def test_judge_calibration_uncertainty_widens_ci_when_calibration_set_is_small() -> None:
    rng = np.random.default_rng(99)
    clusters = np.repeat(np.arange(40, dtype=np.int64), 3)
    decisions = rng.binomial(1, 0.65, size=len(clusters)).astype(np.float64)

    small_cal = JudgeCalibration(tp=17, fn=3, tn=16, fp=4)  # N=40
    large_cal = JudgeCalibration(tp=170, fn=30, tn=160, fp=40)  # N=400, identical rates

    res_small = calibrated_judge_score(decisions, clusters, small_cal, n_boot=1500, seed=42)
    res_large = calibrated_judge_score(decisions, clusters, large_cal, n_boot=1500, seed=42)

    assert res_small.corrected_rate == pytest.approx(res_large.corrected_rate, abs=1e-12)
    assert res_small.ci.width > res_large.ci.width * 1.25


def test_paired_cluster_comparison_returns_cannot_tell_on_noise_and_detects_real_bias() -> None:
    rng = np.random.default_rng(123)
    m = np.arange(35, dtype=np.int64)
    base = rng.normal(0.6, 0.15, size=len(m))

    null_cmp = paired_cluster_comparison(
        base + rng.normal(0.0, 0.05, size=len(m)),
        base + rng.normal(0.0, 0.05, size=len(m)),
        m,
        seed=5,
    )
    assert null_cmp.verdict == "cannot_tell"

    bias_cmp = paired_cluster_comparison(base + 0.15, base, m, seed=5)
    assert bias_cmp.verdict == "a_better"
    assert bias_cmp.p_value_two_sided < 0.001


def test_power_increases_with_icc_and_smaller_delta() -> None:
    m_iid = required_manuscripts_for_power(delta=0.05, sd_paired_cluster=0.20, variants_per_manuscript=4, icc=0.0)
    m_clust = required_manuscripts_for_power(delta=0.05, sd_paired_cluster=0.20, variants_per_manuscript=4, icc=0.6)
    m_big_delta = required_manuscripts_for_power(delta=0.10, sd_paired_cluster=0.20, variants_per_manuscript=4, icc=0.6)
    assert m_clust > m_iid
    assert m_clust > m_big_delta


def test_contamination_audit_catches_leaked_canary() -> None:
    report = audit_contamination(
        case_outputs={"c1": "Clean review text.", "c2": "Leak: CANARY_XYZ_42 inside output."},
        private_canaries={"c1": ["CANARY_ABC_11"], "c2": ["CANARY_XYZ_42"]},
    )
    assert report.flagged_case_ids == ["c2"]
    assert report.leak_rate == pytest.approx(0.5)


def test_contamination_audit_ignores_empty_and_whitespace_canaries() -> None:
    report = audit_contamination(
        case_outputs={"c1": "Clean review text.", "c2": "Another clean review."},
        private_canaries={"c1": ["", "   "], "c2": ["\t\n"]},
    )
    assert report.flagged_case_ids == []
    assert report.leak_rate == 0.0


def test_input_validation_guards_edge_cases() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        JudgeCalibration(tp=-1, fn=2, tn=10, fp=1)
    with pytest.raises(ValueError, match="non-negative"):
        JudgeCalibration(tp=True, fn=2, tn=10, fp=1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rogan_gladen_correct(1.2, 0.9, 0.9)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rogan_gladen_correct(float("nan"), 0.9, 0.9)
    with pytest.raises(ValueError, match="non-empty"):
        naive_iid_bootstrap_ci(np.array([], dtype=np.float64))
    with pytest.raises(ValueError, match="equal length"):
        cluster_bootstrap_ci(np.array([0.1, 0.2, 0.3]), np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="at least 2"):
        paired_cluster_comparison(
            np.array([0.5, 0.6]),
            np.array([0.4, 0.5]),
            np.array([1, 1], dtype=np.int64),
        )
    with pytest.raises(ValueError, match=">= 1"):
        required_manuscripts_for_power(delta=0.05, sd_paired_cluster=0.2, variants_per_manuscript=0)
