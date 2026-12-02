# 90-day restatement of the 6.6% claims anchor

Published percentiles of time to infection among patients infected by day 180, identification from day 3 (Edmiston 2023, Figure 2). Not a patient-level re-derivation.

## Share presenting by day 90

| quantity | value | arithmetic |
|---|---|---|
| share_by_day90_deep | 0.796875 | 0.75 + 0.15 x (90 - 70) / (134 - 70) |
| share_by_day90_superficial | 0.757258 | 0.75 + 0.15 x (90 - 87) / (149 - 87) |
| share_by_day90_weighted_counts | 0.786788 | (10296 x 0.796875 + 3517 x 0.757258) / 13813 |
| share_by_day90_weighted_rates | 0.786671 | (4.9 x 0.796875 + 1.7 x 0.757258) / 6.6 |

## Results at the restated risks

| analysis | point | p | inc_cost | inc_qaly | inmb_100k | dominance | p_ce_100k | p_cost_saving | inmb_100k_mean | inmb_100k_p2_5 | inmb_100k_p97_5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | lower | 4.950% | -601.78601 | 0.0015 | 751.88171 | ciNPWT dominant | 0.9819 | 0.9597 | 688.98423 | 43.17596 | 1477.93902 |
| base | interpolated | 5.193% | -643.5666 | 0.00157 | 801.02458 | ciNPWT dominant | 0.9854 | 0.9671 | 737.45037 | 73.33308 | 1560.68422 |
| base | upper | 5.940% | -772.14321 | 0.0018 | 952.25805 | ciNPWT dominant | 0.9923 | 0.9808 | 886.60127 | 168.11773 | 1820.13157 |
| depth_070_095 | lower | 4.950% | 82.35025 | 0.00025 | -56.85809 | ciNPWT more costly & more effective | 0.3606 | 0.313 | -118.50121 | -774.35135 | 466.74119 |
| depth_070_095 | interpolated | 5.193% | 74.12693 | 0.00027 | -47.38436 | ciNPWT more costly & more effective | 0.3761 | 0.3274 | -109.64269 | -790.09867 | 498.64703 |
| depth_070_095 | upper | 5.940% | 48.8203 | 0.00031 | -18.2297 | ciNPWT more costly & more effective | 0.4172 | 0.3673 | -82.38127 | -828.0191 | 597.78463 |

Break-even baseline risk at $100,000 per QALY: 1.235% (base case) and 6.407% (superficial 0.70, deep 0.95).
