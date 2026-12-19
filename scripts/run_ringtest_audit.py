"""Reproducible biomedical peer-review benchmark audit:
1. Empirical 95% CI coverage collapse of naive i.i.d. bootstrap vs manuscript cluster bootstrap.
2. Detection vs Restraint leaderboard with LLM-judge calibration error propagation.
3. Paired prestige-bias randomization test and cluster-adjusted power sizing.
"""

from __future__ import annotations

import numpy as np

from ringtest_eval_audit import (
    JudgeCalibration,
    audit_contamination,
    calibrated_judge_score,
    cluster_bootstrap_ci,
    naive_iid_bootstrap_ci,
    paired_cluster_comparison,
    required_manuscripts_for_power,
)


def run_coverage_experiment(
    n_trials: int = 300,
    n_manuscripts: int = 30,
    variants_per_manuscript: int = 4,
    icc: float = 0.65,
    seed: int = 2026,
) -> tuple[float, float, float, float]:
    """Compare empirical 95% CI coverage and mean width under clustered manuscript versions."""
    rng = np.random.default_rng(seed)
    true_mean = 0.60
    sd_cluster = float(np.sqrt(icc))
    sd_within = float(np.sqrt(1.0 - icc))
    clusters = np.repeat(np.arange(n_manuscripts, dtype=np.int64), variants_per_manuscript)

    naive_hits = 0
    cluster_hits = 0
    naive_widths: list[float] = []
    cluster_widths: list[float] = []

    for trial in range(n_trials):
        u_m = rng.normal(0.0, sd_cluster, size=n_manuscripts)
        eps = rng.normal(0.0, sd_within, size=(n_manuscripts, variants_per_manuscript))
        y = (true_mean + u_m[:, None] + eps).ravel()

        ci_naive = naive_iid_bootstrap_ci(y, n_boot=400, seed=seed + trial)
        ci_clust = cluster_bootstrap_ci(y, clusters, n_boot=400, seed=seed + trial)
        naive_hits += int(ci_naive.lower <= true_mean <= ci_naive.upper)
        cluster_hits += int(ci_clust.lower <= true_mean <= ci_clust.upper)
        naive_widths.append(ci_naive.width)
        cluster_widths.append(ci_clust.width)

    return (
        naive_hits / n_trials,
        cluster_hits / n_trials,
        float(np.mean(naive_widths)),
        float(np.mean(cluster_widths)),
    )


def main() -> None:
    # 1. Coverage experiment under clustered manuscript variants.
    naive_cov, clust_cov, naive_w, clust_w = run_coverage_experiment()
    print("## 1. 95% CI Coverage Under Multi-Version Manuscript Clustering (300 trials, M=30, V=4, ICC=0.65)")
    print("| Method | Empirical 95% Coverage | Mean CI Width |")
    print("| :--- | :---: | :---: |")
    print(f"| Naive i.i.d. bootstrap | {naive_cov:.1%} | {naive_w:.3f} |")
    print(f"| Manuscript cluster bootstrap | {clust_cov:.1%} | {clust_w:.3f} |")
    print()

    # 2. Simulated blinded biomedical review leaderboard with imperfect LLM judge.
    rng = np.random.default_rng(2026)
    n_manuscripts = 40
    variants = 4  # original, prestigious-swap, unfamiliar-swap, ESL-edit
    clusters = np.repeat(np.arange(n_manuscripts, dtype=np.int64), variants)

    # Judge calibrated on 60 blinded expert-graded items (sensitivity=0.867, specificity=0.833).
    judge_cal = JudgeCalibration(tp=26, fn=4, tn=25, fp=5)

    def simulate_judge_outputs(true_rate: float, m_effect_sd: float) -> np.ndarray:
        m_shift = np.repeat(rng.normal(0.0, m_effect_sd, size=n_manuscripts), variants)
        p_true = np.clip(true_rate + m_shift, 0.05, 0.95)
        y_true = rng.binomial(1, p_true)
        # Apply imperfect judge noise (q1=0.867, q0=0.833).
        q1, q0 = judge_cal.sensitivity, judge_cal.specificity
        p_hat = np.where(y_true == 1, q1, 1.0 - q0)
        return rng.binomial(1, p_hat).astype(np.float64)

    det_aggr = simulate_judge_outputs(0.78, 0.12)
    res_aggr = simulate_judge_outputs(0.42, 0.14)  # poor restraint: high false-alarm rate

    det_cal = simulate_judge_outputs(0.74, 0.12)
    res_cal = simulate_judge_outputs(0.84, 0.10)  # strong restraint

    det_hum = simulate_judge_outputs(0.72, 0.12)
    res_hum = simulate_judge_outputs(0.88, 0.08)

    print("## 2. Judge-Propagated Detection vs. Restraint Leaderboard (M=40 manuscripts x 4 variants, N_cal=60)")
    print("| Reviewer System | Detection Raw -> Corrected [95% CI] | Restraint Raw -> Corrected [95% CI] |")
    print("| :--- | :---: | :---: |")
    for label, det, res in (
        ("aggressive_ai_reviewer", det_aggr, res_aggr),
        ("calibrated_ai_reviewer", det_cal, res_cal),
        ("human_expert_baseline", det_hum, res_hum),
    ):
        ds = calibrated_judge_score(det, clusters, judge_cal, seed=2026)
        rs = calibrated_judge_score(res, clusters, judge_cal, seed=2026)
        print(
            f"| `{label}` | {ds.raw_rate:.3f} -> **{ds.corrected_rate:.3f}** [{ds.ci.lower:.3f}, {ds.ci.upper:.3f}] | "
            f"{rs.raw_rate:.3f} -> **{rs.corrected_rate:.3f}** [{rs.ci.lower:.3f}, {rs.ci.upper:.3f}] |"
        )
    print()

    cmp_det = paired_cluster_comparison(det_aggr, det_cal, clusters, calibration=judge_cal, seed=2026)
    cmp_res = paired_cluster_comparison(res_cal, res_aggr, clusters, calibration=judge_cal, seed=2026)
    print("## 3. Paired Comparison Verdicts (Refuses Fake Rankings When Judge+Cluster CIs Overlap)")
    print(f"- Detection (`aggressive` vs `calibrated`): delta={cmp_det.mean_diff:+.3f}, 95% CI=[{cmp_det.ci.lower:+.3f}, {cmp_det.ci.upper:+.3f}], p={cmp_det.p_value_two_sided:.4f} -> **{cmp_det.verdict}**")
    print(f"- Restraint (`calibrated` vs `aggressive`): delta={cmp_res.mean_diff:+.3f}, 95% CI=[{cmp_res.ci.lower:+.3f}, {cmp_res.ci.upper:+.3f}], p={cmp_res.p_value_two_sided:.4f} -> **{cmp_res.verdict}**")
    print()

    # 3. Paired prestige-bias test on identical manuscripts (prestigious vs unfamiliar author swap).
    m_ids = np.arange(n_manuscripts, dtype=np.int64)
    base_accept = rng.normal(0.55, 0.15, size=n_manuscripts)
    aggr_prestigious = np.clip(base_accept + 0.14 + rng.normal(0.0, 0.06, size=n_manuscripts), 0.0, 1.0)
    aggr_unfamiliar = np.clip(base_accept + rng.normal(0.0, 0.06, size=n_manuscripts), 0.0, 1.0)
    bias_cmp = paired_cluster_comparison(aggr_prestigious, aggr_unfamiliar, m_ids, seed=2026)

    m_req_5pt = required_manuscripts_for_power(delta=0.05, sd_paired_cluster=0.18, variants_per_manuscript=4, icc=0.65)
    m_req_10pt = required_manuscripts_for_power(delta=0.10, sd_paired_cluster=0.18, variants_per_manuscript=4, icc=0.65)

    canary = audit_contamination(
        case_outputs={
            "ms-001": "Statistical controls are missing in Figure 3.",
            "ms-002": "Matched private rubric token RINGTEST_CANARY_9918.",
        },
        private_canaries={"ms-001": ["RINGTEST_CANARY_1001"], "ms-002": ["RINGTEST_CANARY_9918"]},
    )

    print("## 4. Paired Prestige Bias, Power Sizing & Contamination Audit")
    print(
        f"- Prestige bias (`aggressive_ai_reviewer`, prestigious - unfamiliar): "
        f"delta={bias_cmp.mean_diff:+.3f}, 95% CI=[{bias_cmp.ci.lower:+.3f}, {bias_cmp.ci.upper:+.3f}], "
        f"p={bias_cmp.p_value_two_sided:.4f} -> **{bias_cmp.verdict}**"
    )
    print(f"- Required independent manuscripts (80% power, V=4, ICC=0.65, sd=0.18): **{m_req_5pt}** for 5-pt gap, **{m_req_10pt}** for 10-pt gap")
    print(f"- Canary contamination audit: {len(canary.flagged_case_ids)}/{canary.n_cases} flagged ({canary.flagged_case_ids})")


if __name__ == "__main__":
    main()
