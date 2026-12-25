# Routing document errors under a reviewer-time constraint

Technical report · risk-controlled-vlm-evidence-platform

Reviewing one difficult case can consume the time needed for several easy ones. The routing study therefore allocates 20% of expected reviewer minutes. It compares the downstream errors left after review, allowing the two systems to send different numbers of cases to a reviewer.

## Model and split

The synthetic benchmark separates scenario families into 3,600 training cases, 1,080 calibration cases and 1,080 held-out cases. The candidate fits histogram gradient boosting to observable evidence and context. It excludes the frozen rule score, group, gold status and upstream error from the feature set. Isotonic calibration uses only calibration families. The reference ranks risk from handcrafted evidence.

## Held-out trade-off

| Measure | Rule | Learned router |
| --- | ---: | ---: |
| PR-AUC | 0.5890 | 0.6452 |
| Brier loss | 0.1820 | 0.1700 |
| Residual weighted risk | 660 | 593 |
| Critical-error capture | 41.56% | 48.92% |
| Accepted coverage | 80.28% | 81.30% |
| Single-case p95, final run | 0.049 ms | 1.869 ms |

At the same time budget, the observed reduction is 67 weighted units, or 10.15%. The mean resampled candidate-minus-rule difference was −74.768 across 1,000 paired bootstrap draws. The 95% interval [−133.0, −13.95] excludes zero. The resampled estimate and the raw difference describe distinct summaries of the same comparison.

## Which evidence to reproduce

Use the final-run JSON files for latency. The earlier experiment narrative reports a different timing measurement. Both measurements place the candidate below the 25 ms routing limit. Recompute the risk change at the specified reviewer budget and compare each criterion with the promotion record. The learned policy qualified on synthetic operational errors. A study of upstream document understanding would require independent labels and model outputs from that workload.

## Source record

- [Project documentation at 092089834](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/blob/0920898349b9fbd065620d69f14d25704b775ec2/README.md)
- [reports/final_run/baseline_metrics.json](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/blob/0920898349b9fbd065620d69f14d25704b775ec2/reports/final_run/baseline_metrics.json)
- [reports/final_run/candidate_metrics.json](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/blob/0920898349b9fbd065620d69f14d25704b775ec2/reports/final_run/candidate_metrics.json)
- [docs/LEARNED_ROUTING_EXPERIMENT.md](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/blob/0920898349b9fbd065620d69f14d25704b775ec2/docs/LEARNED_ROUTING_EXPERIMENT.md)
- [reports/final_run/promotion_gate.json](https://github.com/ReviveCoding/risk-controlled-vlm-evidence-platform/blob/0920898349b9fbd065620d69f14d25704b775ec2/reports/final_run/promotion_gate.json)
