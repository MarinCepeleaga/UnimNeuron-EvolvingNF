# All 13 prespecified paired contrasts

Differences are left minus right. AP is a proportion; FPR differences are percentage points.
Intervals are pointwise descriptive percentile bootstrap intervals over ten paired seeds.

| Metric / phase | Left | Right | Difference | 95% interval |
|---|---|---|---:|---|
| ap / overall | stable_easy: activation | stable_easy: hst | -0.68424 | [-0.80893, -0.54767] |
| ap / overall | stable_easy: distance | stable_easy: hst | -0.68484 | [-0.80960, -0.54817] |
| ap / overall | stable_hard: activation | stable_hard: hst | -0.03642 | [-0.06085, -0.01507] |
| ap / overall | stable_hard: distance | stable_hard: hst | -0.02802 | [-0.05243, -0.00635] |
| ap / overall | drift_easy: activation | drift_easy: hst | -0.18947 | [-0.23902, -0.14479] |
| ap / overall | drift_easy: distance | drift_easy: hst | -0.19009 | [-0.23966, -0.14542] |
| ap / overall | drift_hard: activation | drift_hard: hst | +0.00406 | [-0.00034, +0.00841] |
| ap / overall | drift_hard: distance | drift_hard: hst | +0.01385 | [+0.00569, +0.02274] |
| false_alarm_rate / transition | drift_none: activation | drift_none: hst | +3.70 | [+0.84, +6.74] |
| false_alarm_rate / transition | drift_none: distance | drift_none: hst | -0.38 | [-0.85, +0.13] |
| false_alarm_rate / transition | drift_none: activation | stable_none: activation | +4.59 | [+1.72, +7.60] |
| false_alarm_rate / transition | drift_none: distance | stable_none: distance | +0.51 | [+0.20, +0.88] |
| false_alarm_rate / transition | drift_none: hst | stable_none: hst | -0.08 | [-0.31, +0.18] |
