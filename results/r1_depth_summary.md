# Depth-specific effectiveness

Infection mix: deep 0.745, superficial 0.255. Base case otherwise (device $250, 24 months, 3% discounting, matched-cost multiplier 0.492).

Superficial RR 0.70 (95% CI 0.53-0.92) and deep RR 0.95 (95% CI 0.76-1.18): Norman 2022, CD009261.pub7, exploratory analysis by SSI type. The 0.59 / 0.66 pair is Patel 2026 (current ref 11), verified from the abstract by the source-verification task; 0.70 / 0.66 combines two sources.

## Break-even baseline 90-day SSI risk

| RR sup / deep | blended RR | break-even $100k | $50k | $150k | cost-neutral | uniform blended RR, $100k |
|---|---|---|---|---|---|---|
| 0.61 / 0.61 | 0.6100 | 1.235% | 1.335% | 1.149% | 1.453% | 1.235% |
| 0.59 / 0.66 | 0.6421 | 1.388% | 1.500% | 1.292% | 1.631% | 1.346% |
| 0.70 / 0.66 | 0.6702 | 1.434% | 1.550% | 1.333% | 1.688% | 1.461% |
| 0.70 / 0.95 | 0.8862 | 6.407% | 6.860% | 6.011% | 7.381% | 4.235% |
| 0.61 / 0.95 | 0.8633 | 5.718% | 6.109% | 5.373% | 6.558% | 3.524% |
| 0.70 / 1.00 | 0.9235 | 15.940% | 16.749% | 15.206% | 17.644% | 6.297% |
| 0.61 / 1.00 | 0.9005 | 12.262% | 12.884% | 11.697% | 13.573% | 4.844% |

The uniform-blended column applies the single mix-weighted RR to all SSI, which keeps the share of prevented infections that are deep at the comparator value. It therefore overstates value when the deep effect is the weaker one.

## Per stratum

| RR sup / deep | stratum | inc cost | inc QALY | INMB $100k | dominance | uniform blended INMB |
|---|---|---|---|---|---|---|
| 0.61 / 0.61 | low | -94.16 | 0.000606 | 154.80 | ciNPWT dominant | 154.80 |
| 0.61 / 0.61 | intermediate | -885.71 | 0.002001 | 1,085.84 | ciNPWT dominant | 1,085.84 |
| 0.61 / 0.61 | high | -1,711.69 | 0.003457 | 2,057.36 | ciNPWT dominant | 2,057.36 |
| 0.59 / 0.66 | low | -56.65 | 0.000536 | 110.22 | ciNPWT dominant | 121.43 |
| 0.59 / 0.66 | intermediate | -761.93 | 0.001768 | 938.73 | ciNPWT dominant | 975.72 |
| 0.59 / 0.66 | high | -1,497.88 | 0.003054 | 1,803.27 | ciNPWT dominant | 1,867.15 |
| 0.70 / 0.66 | low | -46.26 | 0.000525 | 98.72 | ciNPWT dominant | 92.32 |
| 0.70 / 0.66 | intermediate | -727.64 | 0.001731 | 900.78 | ciNPWT dominant | 879.64 |
| 0.70 / 0.66 | high | -1,438.65 | 0.002991 | 1,737.71 | ciNPWT dominant | 1,701.20 |
| 0.70 / 0.95 | low | 182.26 | 0.000103 | -171.96 | ciNPWT more costly & more effective | -131.93 |
| 0.70 / 0.95 | intermediate | 26.47 | 0.000340 | 7.52 | ciNPWT more costly & more effective | 139.62 |
| 0.70 / 0.95 | high | -136.10 | 0.000587 | 194.81 | ciNPWT dominant | 422.98 |
| 0.61 / 0.95 | low | 173.76 | 0.000112 | -162.55 | ciNPWT more costly & more effective | -108.11 |
| 0.61 / 0.95 | intermediate | -1.59 | 0.000370 | 38.58 | ciNPWT dominant | 218.23 |
| 0.61 / 0.95 | high | -184.56 | 0.000639 | 248.45 | ciNPWT dominant | 558.76 |
| 0.70 / 1.00 | low | 221.66 | 0.000030 | -218.63 | ciNPWT more costly & more effective | -170.60 |
| 0.70 / 1.00 | intermediate | 156.49 | 0.000100 | -146.49 | ciNPWT more costly & more effective | 12.03 |
| 0.70 / 1.00 | high | 88.48 | 0.000173 | -71.21 | ciNPWT more costly & more effective | 202.60 |
| 0.61 / 1.00 | low | 213.16 | 0.000039 | -209.22 | ciNPWT more costly & more effective | -146.78 |
| 0.61 / 1.00 | intermediate | 128.43 | 0.000130 | -115.43 | ciNPWT more costly & more effective | 90.64 |
| 0.61 / 1.00 | high | 40.02 | 0.000225 | -17.57 | ciNPWT more costly & more effective | 338.38 |

## Weakest deep-SSI relative risk still cost-effective

| RR sup | stratum | criterion | max deep RR |
|---|---|---|---|
| 0.70 | low | cost_neutral | 0.7187 |
| 0.70 | low | 50k | 0.7442 |
| 0.70 | low | 100k | 0.7658 |
| 0.70 | low | 150k | 0.7842 |
| 0.70 | intermediate | cost_neutral | 0.9398 |
| 0.70 | intermediate | 50k | 0.9467 |
| 0.70 | intermediate | 100k | 0.9524 |
| 0.70 | intermediate | 150k | 0.9574 |
| 0.70 | high | cost_neutral | 0.9803 |
| 0.70 | high | 50k | 0.9837 |
| 0.70 | high | 100k | 0.9866 |
| 0.70 | high | 150k | 0.9891 |
| 0.61 | low | cost_neutral | 0.7295 |
| 0.61 | low | 50k | 0.7546 |
| 0.61 | low | 100k | 0.7758 |
| 0.61 | low | 150k | 0.7940 |
| 0.61 | intermediate | cost_neutral | 0.9506 |
| 0.61 | intermediate | 50k | 0.9571 |
| 0.61 | intermediate | 100k | 0.9625 |
| 0.61 | intermediate | 150k | 0.9672 |
| 0.61 | high | cost_neutral | 0.9911 |
| 0.61 | high | 50k | 0.9941 |
| 0.61 | high | 100k | 0.9967 |
| 0.61 | high | 150k | 0.9989 |
| 0.59 | low | cost_neutral | 0.7319 |
| 0.59 | low | 50k | 0.7569 |
| 0.59 | low | 100k | 0.7781 |
| 0.59 | low | 150k | 0.7962 |
| 0.59 | intermediate | cost_neutral | 0.9530 |
| 0.59 | intermediate | 50k | 0.9594 |
| 0.59 | intermediate | 100k | 0.9648 |
| 0.59 | intermediate | 150k | 0.9694 |
| 0.59 | high | cost_neutral | 0.9935 |
| 0.59 | high | 50k | 0.9964 |
| 0.59 | high | 100k | 0.9989 |
| 0.59 | high | 150k | 1.0011 |
