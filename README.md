# Risk-Controlled VLM Evidence Platform

<!-- README_BADGES_START -->
[![CI](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/actions/workflows/codeql.yml)
<!-- README_BADGES_END -->

Version: 0.7.1

When only one in five document decisions can receive human review, which errors should reviewers see first? The system verifies the evidence behind each decision and uses calibrated risk to rank cases for review.

On 1,080 held-out synthetic cases with simulated VLM errors, the learned router reduced residual weighted risk from 660 to 593 versus a handcrafted rule at 20% review capacity. Critical-error capture rose from 41.56% to 48.92%. [Held-out results](reports/final_run/public_evidence_summary.json)

## Core Capabilities

- Validates source-grounded evidence, mandatory decision slots, provenance, and unsafe or invalid decision states.
- Compares a frozen handcrafted risk baseline with a learned calibrated risk-routing policy.
- Routes high-risk cases under explicit human-review capacity constraints.
- Applies predefined promotion gates for ranking quality, calibration, residual risk, critical-error capture, false-greenlight behavior, review budget, latency, and bootstrap uncertainty.
- Publishes transactional run artifacts with checksum-based manifest validation.
- Includes Windows-specific publication-lock and PID-liveness portability regression coverage.

<!-- README_VISUALS_START -->
## System Architecture

```mermaid
flowchart LR
    A[Document and VLM evidence] --> B[Evidence integrity and provenance checks]
    B --> C[Decision engine and mandatory-slot validation]
    C --> D{Calibrated risk routing}
    D -->|Low-risk case| E[Bounded automated decision]
    D -->|High-risk case| F[Capacity-constrained human review]
    E --> G[Promotion gates]
    F --> G
    G --> H[Transactional publication]
    H --> I[Checksum-backed public evidence]
```

## Risk-Routing Performance Across Review Capacity

![Held-out risk-routing performance across constrained review capacity](docs/assets/risk_routing_performance.svg)

The SVG is generated deterministically from
[`baseline_metrics.json`](reports/final_run/baseline_metrics.json),
[`candidate_metrics.json`](reports/final_run/candidate_metrics.json), and
[`public_evidence_summary.json`](reports/final_run/public_evidence_summary.json).
<!-- README_VISUALS_END -->

## Held-Out Evaluation

The final experiment used a synthetic, group-held-out operational-error benchmark with 3,600 training cases, 1,080 calibration cases, and 1,080 held-out evaluation cases.

At a 20% human-review capacity:

| Metric | Frozen Handcrafted Baseline | Learned Calibrated Router |
|---|---:|---:|
| AUROC | 0.7544 | 0.7867 |
| PR-AUC | 0.5890 | 0.6452 |
| Brier score, lower is better | 0.1820 | 0.1700 |
| ECE-10, lower is better | 0.0455 | 0.0379 |
| Residual weighted risk, lower is better | 660 | 593 |
| Critical-error capture | 41.6% | 48.9% |
| Single-case p95 routing latency | 0.05 ms | 1.87 ms |

The learned router reduced held-out residual weighted risk from 660 to 593, an observed change of −67 (10.2% lower), and raised critical-error capture by 7.4 percentage points. Averaging the candidate-minus-baseline differences over 1,000 paired bootstrap samples gave −74.768 (95% CI −133.0 to −13.95).

## Run Local Qualification

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\RUN_LEARNED_RISK_ROUTING.ps1
```

The qualification workflow runs static checks, type checks, tests, the held-out routing experiment, promotion gates, and artifact validation.

### Check review constraints independently

From the repository root with Python 3.11 to 3.13, run the review and risk-bound tests without starting the routing experiment.

```sh
python -m pip install -e ".[api,dev,datasets]"
python -m pytest -q tests/test_review_qualification.py tests/test_risk_gate_exact.py
```

Review capacity is a fraction of total expected review minutes between 0 and 1. Case and result IDs must match. Policy qualification requires at least 50 bootstrap draws. The [qualification tests](tests/test_review_qualification.py) cover promotion, rejection and retention of the existing policy.

## Final Evidence

The [published run](reports/final_run/README.md) includes the [model card](reports/final_run/model_card.md) and [checksums](reports/final_run/SHA256SUMS.txt). Compare a new run against these records at the same 20% review capacity.

- `public_evidence_summary.json`
- `baseline_metrics.json`
- `candidate_metrics.json`
- `per_group_metrics.json`
- `feature_schema.json`
- `experiment_config.json`
- `promotion_gate.json`
- `model_card.md`
- `SHA256SUMS.txt`

Raw model binaries and held-out prediction records are intentionally excluded from the public repository.

## Verification Status

- Ruff lint and formatting checks: PASS
- Mypy: PASS
- Pytest: 135 passed, 1 skipped
- Windows local qualification pipeline: PASS
- Final artifact validation: PASS
- Promotion decision: `PROMOTE_LEARNED_ROUTER`

## Scope and Claim Boundary

The results demonstrate improved risk-routing allocation against a frozen handcrafted baseline on a synthetic group-held-out operational-error benchmark. They do not claim improved real-world VLM accuracy, production deployment, or customer-facing impact.

## Technical report

[PDF, 6 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
