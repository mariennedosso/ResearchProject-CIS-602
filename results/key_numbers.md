# Key numbers (frozen Nov 23, 2026)
Every number quoted in the report and slides comes from this file.

## Data
- Training set: 2019, 60,596 applications (80%)
- Test sets: 2019 = 15,149 (20% test set); 2023 = 53,385; 2024 = 54,576; 2025 = 56,479
- About 95% of applications approved in every period

## RQ1: Performance of the frozen raw model (XGBoost) [results/rq1.csv]
| Year | AUC (95% CI) | Recall (95% CI) | Balanced accuracy (95% CI) | F1 |
|---|---|---|---|---|
| 2019 | 0.763 (0.743–0.783) | 0.812 (0.805–0.818) | 0.701 (0.683–0.718) | 0.886 |
| 2023 | 0.771 (0.761–0.782) | 0.797 (0.793–0.801) | 0.706 (0.697–0.715) | 0.877 |
| 2024 | 0.764 (0.753–0.774) | 0.789 (0.786–0.793) | 0.699 (0.690–0.708) | 0.872 |
| 2025 | 0.755 (0.744–0.766) | 0.805 (0.802–0.809) | 0.693 (0.684–0.703) | 0.881 |
- AUC and balanced accuracy: CIs overlap with 2019 in every year → no significant change
- Recall: significantly lower than 2019 in 2023 and 2024 (CIs do not overlap); lowest in 2024 (−0.023); 2025 overlaps with 2019
- Precision: stable, 0.973–0.975

## RQ2: Fairness of the raw model (equal opportunity gap = TPR max − min) [results/rq2_gap.csv]
| Year | Gap (95% CI) | Highest TPR | Lowest TPR |
|---|---|---|---|
| 2019 | 0.157 (0.115–0.201) | Asian | Black |
| 2023 | 0.198 (0.177–0.216) | White | Black |
| 2024 | 0.238 (0.218–0.256) | White | Black |
| 2025 | 0.236 (0.219–0.253) | White | Black |
- 2024 and 2025: significantly larger than 2019 (CIs do not overlap)
- TPR Black: 0.703 → 0.621 → 0.581 → 0.597; TPR White: 0.815 → 0.819 → 0.818 → 0.832
- TPR Hispanic: 0.741 → 0.671 → 0.627 → 0.673; TPR Asian: 0.860 → 0.788 → 0.774 → 0.778

## RQ3: Bias correction (ExponentiatedGradient, trained on 2019, frozen) [results/rq3.csv]
| Year | Raw gap | Corrected gap (95% CI) | Corrected AUC | Corrected balanced acc. |
|---|---|---|---|---|
| 2019 | 0.157 | 0.067 (0.041–0.115) | 0.725 (raw 0.763) | 0.687 (raw 0.701) |
| 2023 | 0.198 | 0.128 (0.110–0.147) | 0.740 | 0.697 |
| 2024 | 0.238 | 0.178 (0.160–0.198) | 0.728 | 0.688 |
| 2025 | 0.236 | 0.154 (0.138–0.170) | 0.720 | 0.683 |
- Corrected TPR Black: 0.804 (2019) → 0.646 (2024); White stays 0.82–0.83
- Corrected model fairer than raw in every year

## SHAP (raw model) [results/shap_importance.csv]
- Top 3 inputs in 2019 and 2024: debt-to-income, loan amount, loan-to-value
- 2024: large loan amounts pushed many applicants toward denial (rare in 2019)

## Extension 1: Re-correction (retrained on 2023) [results/ext_recorrection.csv]
| Year | Raw | Corrected on 2019 | Corrected on 2023 (95% CI) | AUC (2023 fix) |
|---|---|---|---|---|
| 2024 | 0.238 | 0.178 | 0.059 (0.043–0.074) | 0.738 |
| 2025 | 0.236 | 0.154 | 0.068 (0.052–0.084) | 0.732 |

## Extension 2: Shift by group, 2019 → 2024 [results/ext_shift_by_group.csv]
| Group | Median DTI 2019 → 2024 | High DTI (>43%) change | Loan change | TPR drop (raw) |
|---|---|---|---|---|
| White | 36 → 39 | +9.6 pts | +31.1% | −0.003 |
| Black | 43 → 45 | +11.7 pts | +38.3% | 0.122 |
| Hispanic | 41 → 44 | +14.7 pts | +27.9% | 0.114 |
| Asian | 39 → 42 | +11.8 pts | +32.7% | 0.086 |

## Extension 3: Logistic regression vs XGBoost [results/ext_lr_vs_xgb.csv]
| Year | LR gap | XGB gap | LR AUC | XGB AUC |
|---|---|---|---|---|
| 2019 | 0.252 | 0.157 | 0.691 | 0.763 |
| 2023 | 0.256 | 0.198 | 0.732 | 0.771 |
| 2024 | 0.263 | 0.238 | 0.716 | 0.763 |
| 2025 | 0.232 | 0.236 | 0.714 | 0.755 |

## Extension 4: Five fairness measures [results/ext_fairness_measures.csv]
| Measure | Raw 2019 → 2024 | Corrected 2019 → 2024 |
|---|---|---|
| Equal opportunity gap | 0.157 → 0.238 | 0.067 → 0.178 |
| Equalized odds gap | 0.157 → 0.238 | 0.100 → 0.178 |
| Demographic parity gap | 0.164 → 0.262 | 0.068 → 0.205 |
| Predictive parity gap | 0.028 → 0.038 | 0.043 → 0.041 |
| Disparate impact ratio | 0.802 → 0.674 (below 0.8) | 0.919 → 0.747 |

## Extension 5: Three types of fixes, all trained on 2019 and frozen [results/ext_fix_types.csv]
| Fix | 2019 | 2023 | 2024 | 2025 | AUC 2019 |
|---|---|---|---|---|---|
| Raw (no fix) | 0.157 | 0.198 | 0.238 | 0.236 | 0.763 |
| Pre: reweighting | 0.094 | 0.149 | 0.191 | 0.181 | 0.761 |
| In: ExponentiatedGradient | 0.067 | 0.128 | 0.178 | 0.154 | 0.725 |
| Post: ThresholdOptimizer | 0.021 | 0.109 | 0.163 | 0.151 | 0.706 |
- 2024–2025: CIs of the three fixes overlap → no fix clearly better after the shift
- All fixes fairer than raw in 2023–2025