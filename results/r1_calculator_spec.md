# Local-input calculator specification (.xlsx)

## User inputs (any single currency, same price year)

| cell name | meaning | US example |
|---|---|---|
| C | net device acquisition cost per patient (plus any added application cost) | 250 |
| S | 24-month SSI-attributable cost per infection borne by the decision maker, weighted over deep and superficial, undiscounted | 44783.95 |
| L | willingness to pay per QALY; 0 for the cost-neutral criterion (a hospital under bundled or per-diem/DRG payment that bears infection cost) | 100000 |
| p | local 90-day all-SSI risk without the device (proportion) | 0.066 |
| RR | relative risk with the device (uniform mode) | 0.61 |
| RRs, RRd | superficial and deep relative risk (depth mode) | 0.70, 0.95 |

## Constants (full precision in r1_calculator_constants.csv)

Q = 0.0796
kc = 0.9852315190848884
kq = 0.9767544146113438
f = 0.745   (deep fraction)
rho_d = 1.1986359172650833
rho_s = 0.41967153583338457
Qd = 0.10000000000000002
Qs = 0.02
kcd = 0.9852037049337994
kcs = 0.9854636108197049
kqd = 0.9758369665941814
kqs = 0.9901563513326362

## Formulas

Value of one SSI avoided, uniform mode:      V = kc*S + L*kq*Q
Benefit per unit baseline risk, uniform:     B = (1-RR)*V
Depth mode:  B = f*(1-RRd)*(kcd*rho_d*S + L*kqd*Qd) + (1-f)*(1-RRs)*(kcs*rho_s*S + L*kqs*Qs)

Incremental cost       = C - p*B evaluated with L = 0
Incremental QALYs      = p*(1-RR)*kq*Q           (depth: p*[f*(1-RRd)*kqd*Qd + (1-f)*(1-RRs)*kqs*Qs])
Net monetary benefit   = p*B - C
Break-even risk        = C / B                    (if B <= 0 or C/B > 1: "not attainable")
Maximum device price   = p*B
Maximum uniform RR     = 1 - C / (p*V)            (if negative: "not attainable")
Price ratio c = C/S; WTP ratio k = L/S; break-even risk = c / [(1-RR)*(kc + k*kq*Q)]

Flag results outside the modeled risk range 0.5% to 15%.

## What the user cannot change

QALY loss per SSI, infection mix, cost time profile, onset timing, 24-month horizon, 3% discounting,
cohort age and mortality. S is the only cost input: enter the cost the decision maker actually bears.

## Tests

The spreadsheet must reproduce every row of r1_calculator_test_vectors.csv (engine values) to
within 0.001% relative. The two synthetic rows use arbitrary numbers for testing only; they are
not country estimates and must not be shown as examples of any health system. In the workbook,
max_uniform_rr replaces both depth-specific inputs with one common RR.
