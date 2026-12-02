# Anchor-window, age and verification analyses

## Break-even thresholds and anchors

Each threshold solves incremental net monetary benefit = 0 for the baseline risk itself. The anchors 2.0%, 6.6% and 11.4% are points at which results are read off that axis; no anchor enters the solution. A window mismatch therefore moves where a stratum sits relative to a threshold, not the threshold.

## Reduction each anchor needs to reach break-even

| stratum | anchor | to break-even $100k | $50k | $150k | to lose cost saving |
|---|---|---|---|---|---|
| low | 2.0% | 38.2% | 33.2% | 42.5% | 27.4% |
| intermediate | 6.6% | 81.3% | 79.8% | 82.6% | 78.0% |
| high | 11.4% | 89.2% | 88.3% | 89.9% | 87.3% |

## Anchors reduced

| stratum | reduction | risk | inc cost | inc QALY | INMB $100k | dominance |
|---|---|---|---|---|---|---|
| low | 0.0% | 2.00% | -94.16 | 0.000606 | 154.80 | ciNPWT dominant |
| low | 10.0% | 1.80% | -59.74 | 0.000546 | 114.32 | ciNPWT dominant |
| low | 25.0% | 1.50% | -8.12 | 0.000455 | 53.60 | ciNPWT dominant |
| low | 50.0% | 1.00% | 77.92 | 0.000303 | -47.60 | ciNPWT more costly & more effective |
| intermediate | 0.0% | 6.60% | -885.71 | 0.002001 | 1,085.84 | ciNPWT dominant |
| intermediate | 10.0% | 5.94% | -772.14 | 0.001801 | 952.26 | ciNPWT dominant |
| intermediate | 25.0% | 4.95% | -601.79 | 0.001501 | 751.88 | ciNPWT dominant |
| intermediate | 50.0% | 3.30% | -317.86 | 0.001001 | 417.92 | ciNPWT dominant |
| high | 0.0% | 11.40% | -1,711.69 | 0.003457 | 2,057.36 | ciNPWT dominant |
| high | 10.0% | 10.26% | -1,515.52 | 0.003111 | 1,826.63 | ciNPWT dominant |
| high | 25.0% | 8.55% | -1,221.27 | 0.002593 | 1,480.52 | ciNPWT dominant |
| high | 50.0% | 5.70% | -730.84 | 0.001728 | 903.68 | ciNPWT dominant |

## Starting age

| age | stratum | p | inc_cost | inc_qaly | inmb_50k | inmb_100k | inmb_150k | dominance |
|---|---|---|---|---|---|---|---|---|
| 45.0 | low | 0.02 | -94.445091 | 0.000609 | 124.876453 | 155.307815 | 185.739177 | ciNPWT dominant |
| 45.0 | intermediate | 0.066 | -886.6688 | 0.002008 | 987.092295 | 1087.51579 | 1187.939285 | ciNPWT dominant |
| 45.0 | high | 0.114 | -1713.337018 | 0.003469 | 1886.795783 | 2060.254547 | 2233.713311 | ciNPWT dominant |
| 60.0 | low | 0.02 | -94.155963 | 0.000606 | 124.478327 | 154.800691 | 185.123055 | ciNPWT dominant |
| 60.0 | intermediate | 0.066 | -885.714678 | 0.002001 | 985.77848 | 1085.842281 | 1185.906082 | ciNPWT dominant |
| 60.0 | high | 0.114 | -1711.68899 | 0.003457 | 1884.526465 | 2057.36394 | 2230.201415 | ciNPWT dominant |
| 75.0 | low | 0.02 | -93.252784 | 0.0006 | 123.237191 | 153.221598 | 183.206005 | ciNPWT dominant |
| 75.0 | intermediate | 0.066 | -882.734189 | 0.001979 | 981.682731 | 1080.631273 | 1179.579816 | ciNPWT dominant |
| 75.0 | high | 0.114 | -1706.540871 | 0.003418 | 1877.45199 | 2048.363109 | 2219.274227 | ciNPWT dominant |

| age | breakeven_risk_cost_neutral | breakeven_risk_50k | breakeven_risk_100k | breakeven_risk_150k |
|---|---|---|---|---|
| 45.0 | 0.0145161 | 0.0133377 | 0.0123363 | 0.0114748 |
| 60.0 | 0.0145283 | 0.0133519 | 0.0123518 | 0.011491 |
| 75.0 | 0.0145665 | 0.0133963 | 0.0124001 | 0.0115419 |

## Scenario-stratum cells whose INMB sign differs from the base case

Panel table3c (the Table 3C decision) adds 0.59/0.66, 0.70/0.95, 0.61/0.95 and 0.70/1.00 to the submitted scenarios. The other depth panels also keep 0.70/0.66. 0.61/0.61 is the base case and 0.61/1.00 equals the existing superficial-only row.

| panel | scenarios | cells | cells_sign_changed | low | intermediate | high |
|---|---|---|---|---|---|---|
| submitted panel | 23 | 69 | 7 | 5 | 1 | 1 |
| table3c | 27 | 81 | 12 | 8 | 2 | 2 |
| submitted + depth | 28 | 84 | 12 | 8 | 2 | 2 |
| submitted + depth + age | 30 | 90 | 12 | 8 | 2 | 2 |
| submitted + depth + age + anchor | 33 | 99 | 13 | 9 | 2 | 2 |

Table 3C cells whose sign differs from the base case:

| scenario | stratum | inmb_100k |
|---|---|---|
| effect_superficial_only | low | -209.22 |
| effect_superficial_only | intermediate | -115.43 |
| effect_superficial_only | high | -17.57 |
| medicare_6mo_horizon | low | -49.21 |
| rr_attenuated | low | -94.31 |
| horizon_90d | low | -17.18 |
| decol_residual_attenuated | low | -125.82 |
| depth_070_095 | low | -171.96 |
| depth_061_095 | low | -162.55 |
| depth_070_100 | low | -218.63 |
| depth_070_100 | intermediate | -146.49 |
| depth_070_100 | high | -71.21 |

## Verification facts

| id | value | description |
|---|---|---|
| latest_charge_cycle | 15.0 | latest month at which any SSI payment tranche is charged (onset cycle 3 + 12) |
| threshold_reporting_basis | 0.012351757565725204 | break-even risk, discounted, half-cycle |
| threshold_engine_undiscounted | 0.012194492506058571 | break-even risk, engine, undiscounted, no half-cycle |
| threshold_hand_closed_form | 0.012153538700604373 | p* = C / [(1-RR)(SSI cost + WTP x QALY loss)] |
| reldiff_engine_vs_hand_pct | 0.3369702147092424 | engine undiscounted vs closed form, % relative |
| reldiff_reporting_vs_engine_undisc_pct | 1.2896400533970453 | discounting effect, % relative |
| reldiff_reporting_vs_hand_pct | 1.6309559709632104 | reporting basis vs hand closed form, % relative |
| absdiff_engine_vs_hand_pp | 0.004095380545419795 | absolute difference, percentage points |
| qaly_loss_per_ssi_undisc | 0.07959999999999999 | mix-weighted QALY loss per SSI, undiscounted |
| ssi_cost_weighted_matched_2025 | 44783.950286163476 | weighted 24-month SSI payment x 0.492, 2025 USD |
| ssi_cost_deep_matched_2025 | 53679.651330009445 | deep SSI 24-month payment x 0.492, 2025 USD |
| ssi_cost_sup_matched_2025 | 18794.54919728017 | superficial SSI 24-month payment x 0.492, 2025 USD |
| penn_increment_2013 | 20440.0 | Pennington matched direct-cost increment, 2013 USD (35,432 - 14,992) |
| cpi_2013 | 425.134 | BLS medical-care CPI 2013 annual average |
| cpi_2019 | 498.413 | BLS medical-care CPI 2019 annual average |
| penn_increment_2019 | 23963.178009756924 | matched increment, 2019 USD |
| edmiston_mcr_deep_0_6_2019 | 48662.0 | denominator: Edmiston MEDICARE deep SSI 0-6 month increment, 2019 USD |
| attribution_ratio | 0.49244128909121954 | matched / all-cause ratio (multiplier 0.492) |
| weighted_24mo_2019 | 78206.4 | weighted 24-month commercial all-cause increment per SSI, 2019 USD |
| weighted_24mo_2025 | 91024.28919951926 | same, 2025 USD |
| inflation_2019_2025 | 1.1638982129278328 | price factor 2019 to 2025 used by the model |
| multiplier_low_derived | 0.30640942441739966 | range low = matched increment / weighted 24-month increment |
| multiplier_high_derived | 1.1986359172650833 | range high = deep 24-month increment / weighted |
| mueller_effectiveness | 0.7 | Mueller 2026 base effectiveness |
| mueller_ssi_cost | 18899.0 | Mueller 2026 cost per SSI, USD |
| mueller_n_swept_rates | 9.0 | number of SSI rates Mueller 2026 tabulates |
| mueller_swept_rate_min_pct | 0.5 | lowest tabulated SSI rate, % |
| mueller_swept_rate_max_pct | 20.0 | highest tabulated SSI rate, % |
| threshold_mueller_derived_495 | 0.037416945718972285 | DERIVED, not printed by Mueller: 495 / (0.7 x 18899) |
| threshold_mueller_derived_830 | 0.06273952514494342 | DERIVED, not printed by Mueller: 830 / (0.7 x 18899) |
