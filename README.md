> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`stats.judge_cluster_audit` and `invaria.adapters.astera`).

# ringtest-eval-audit

[![CI](https://github.com/zuhalsicim/ringtest-eval-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/ringtest-eval-audit/actions/workflows/ci.yml)

Cluster-aware, judge-error-propagating statistical evaluation primitives for biomedical peer-review benchmarks where each manuscript appears in multiple controlled variants (original, prestige-swapped, language-edited, or defect-seeded).

## Quickstart

```bash
uv sync --dev
uv run pytest -v
uv run python scripts/run_ringtest_audit.py
```

## What this tests

1. **Clustered variance collapse (`cluster_bootstrap_ci` vs `naive_iid_bootstrap_ci`):** When each manuscript appears in multiple variants, observation-level i.i.d. resampling understates variance and inflates false-positive rankings.
2. **LLM-as-judge calibration & uncertainty propagation (`calibrated_judge_score`):** Applies Rogan-Gladen bias correction from a blinded expert calibration set `(TP, FN, TN, FP)` and jointly resamples both clustered test manuscripts and calibration counts so finite-sample judge error widens the reported 95% confidence interval.
3. **Detection vs. Restraint and honest uncertainty (`paired_cluster_comparison`):** Scores defect detection separately from restraint (avoiding false alarms and unnecessary-experiment scope creep) and returns `cannot_tell` whenever the cluster-and-judge-propagated 95% CI crosses zero.
4. **Paired bias, cluster power sizing, and canary contamination (`required_manuscripts_for_power`, `audit_contamination`):** Exact paired cluster sign-flip randomization tests for prestige/language bias, design-effect-adjusted sample sizing (`DEFF = 1 + (V - 1) * ICC`), and private canary leak checks.

## Reproducible output (`uv run python scripts/run_ringtest_audit.py`)

### 1. 95% CI coverage under multi-version manuscript clustering (`300` trials, `M=30`, `V=4`, `ICC=0.65`)

| Method | Empirical 95% Coverage | Mean CI Width |
| :--- | :---: | :---: |
| Naive i.i.d. bootstrap | `74.0%` | `0.348` |
| Manuscript cluster bootstrap | `92.7%` | `0.593` |

### 2. Judge-propagated detection vs. restraint (`M=40` manuscripts x `4` variants, `N_cal=60` blinded expert labels)

| Reviewer System | Detection Raw -> Corrected [95% CI] | Restraint Raw -> Corrected [95% CI] |
| :--- | :---: | :---: |
| `aggressive_ai_reviewer` | `0.725` -> **`0.798`** `[0.649, 1.000]` | `0.537` -> **`0.530`** `[0.344, 0.710]` |
| `calibrated_ai_reviewer` | `0.644` -> **`0.682`** `[0.512, 0.878]` | `0.744` -> **`0.824`** `[0.662, 1.000]` |
| `human_expert_baseline` | `0.694` -> **`0.753`** `[0.586, 0.966]` | `0.800` -> **`0.905`** `[0.750, 1.000]` |

* **Detection (`aggressive` vs `calibrated`):** `delta = +0.116`, 95% CI `[-0.026, +0.272]`, `p = 0.1612` -> **`cannot_tell`** (refuses a false ranking once judge and cluster variance are propagated).
* **Restraint (`calibrated` vs `aggressive`):** `delta = +0.295`, 95% CI `[+0.139, +0.488]`, `p = 0.0010` -> **`a_better`**.
* **Prestige bias (`aggressive_ai_reviewer`, prestigious minus unfamiliar):** `delta = +0.114`, 95% CI `[+0.085, +0.142]`, `p = 0.0002`.
* **Cluster-adjusted power sizing (`80%` power, `V=4`, `ICC=0.65`, `sd=0.18`):** **`76`** independent manuscripts for a 5-point gap; **`19`** for a 10-point gap.

## Run locally

```bash
uv sync --dev
uv run ruff check .
uv run mypy --strict src tests
uv run pytest -v
uv run python scripts/run_ringtest_audit.py
```

## Scope and limitations

* The demonstration script uses synthetic paired biomedical manuscript outcomes so every number reproduces deterministically on CPU with zero gated data or API keys.
* Rogan-Gladen correction assumes judge sensitivity and specificity are approximately invariant between the blinded expert calibration sample and the evaluated reviewer outputs; per-system judge calibration should be used if judge error rates depend strongly on review style or length.

## License

MIT.
