"""
r1_window.py -- restatement of the 6.6% claims anchor to a 90-day window (R2.3).

Source: Edmiston 2023 (Infect Control Hosp Epidemiol 44:88-95), full text. SSI was identified
from postoperative day 3 to day 180 (13,813 infections: 10,296 deep, 3,517 superficial).
Figure 2 (cumulative proportion of infected patients by day) labels these percentiles:
deep 25th day 13, 50th day 28, 75th day 70, 90th day 134; superficial 26, 44, 87, 149.

By day 90 more than 75% and fewer than 90% of each depth had presented. The restated anchor is
6.6% x the share presenting by day 90: bounds 0.75 and 0.90, and a point value from linear
interpolation between the labelled 75th and 90th percentiles, weighted by the case counts.

Assumptions: the curve describes patients infected by day 180, with identification starting on
day 3. This is a published-aggregate restatement, not a patient-level re-derivation. The model's
74.5% deep share, onset timing and costs are held unchanged.

Nothing here changes base-case behaviour; the 2.0% and 11.4% anchors are not restated.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import model
import r1_common as C
import r1_psa as R

ANCHOR = 0.066
#: depth -> (day of 75th percentile, day of 90th percentile, number of infections)
PCTL = {"deep": (70, 134, 10296), "superficial": (87, 149, 3517)}
RATES = {"deep": 4.9, "superficial": 1.7}        # percent of the cohort, cross-check weighting
DAY = 90


def share_by_day(d75, d90, day=DAY):
    assert d75 <= day <= d90
    return 0.75 + (0.90 - 0.75) * (day - d75) / (d90 - d75)


def main() -> None:
    share = {k: share_by_day(a, b) for k, (a, b, _) in PCTL.items()}
    n = {k: v[2] for k, v in PCTL.items()}
    by_count = sum(share[k] * n[k] for k in n) / sum(n.values())
    by_rate = sum(share[k] * RATES[k] for k in RATES) / sum(RATES.values())
    assert abs(by_count - by_rate) < 5e-4

    derivation = pd.DataFrame(
        [{"quantity": f"share_by_day90_{k}", "value": share[k],
          "arithmetic": f"0.75 + 0.15 x (90 - {PCTL[k][0]}) / ({PCTL[k][1]} - {PCTL[k][0]})"}
         for k in PCTL]
        + [{"quantity": "share_by_day90_weighted_counts", "value": by_count,
            "arithmetic": f"({n['deep']} x {share['deep']:.6f} + {n['superficial']} x "
                          f"{share['superficial']:.6f}) / {sum(n.values())}"},
           {"quantity": "share_by_day90_weighted_rates", "value": by_rate,
            "arithmetic": f"(4.9 x {share['deep']:.6f} + 1.7 x {share['superficial']:.6f}) / 6.6"}])
    C.write_csv(derivation, "r1_window_derivation.csv")

    points = (("lower", 0.75), ("interpolated", by_count), ("upper", 0.90))
    thr = C.read_csv("r1_depth_thresholds.csv").set_index("scenario")

    rows = []
    for key, rr_s, rr_d, scen in (("base", None, None, "depth_061_061"),
                                  ("depth_070_095", 0.70, 0.95, "depth_070_095")):
        for point, f in points:
            p = ANCHOR * f
            if key == "base":
                a, b = model.run_pair(p_base=p)
                inc = model.incremental(b, a, wtp=C.WTP)
            else:
                a, b, inc = C.depth_inc(p, rr_s, rr_d)
            rows.append({"analysis": key, "point": point, "share_by_day90": f, "p": p,
                         "inc_cost": inc["inc_cost"], "inc_qaly": inc["inc_qaly"],
                         "inmb_100k": inc["inmb"], "dominance": inc["dominance"],
                         "breakeven_100k": float(thr.loc[scen, "breakeven_risk_100k"]),
                         "above_breakeven": bool(p > thr.loc[scen, "breakeven_risk_100k"])})
    det = pd.DataFrame(rows)
    assert (det.above_breakeven == (det.inmb_100k > 0)).all()

    pv = np.array([ANCHOR * f for _, f in points])
    pos = {point: i for i, (point, _) in enumerate(points)}
    psa = []
    with ProcessPoolExecutor(initializer=R._init) as pool:
        for name, key in (("primary", "base"), ("depth_070_095", "depth_070_095")):
            sw = R.sweep(pool, name, pv, pos)
            acc = R.acceptability(sw, pv)
            for point, i in pos.items():
                inmb = C.WTP * sw["inc_qaly"][i] - sw["inc_cost"][i]
                psa.append({"analysis": key, "point": point, "p": pv[i],
                            "p_ce_100k": acc.p_ce_100k[i], "p_cost_saving": acc.p_cost_saving[i],
                            "inmb_100k_mean": inmb.mean(),
                            "inmb_100k_p2_5": np.percentile(inmb, 2.5),
                            "inmb_100k_p97_5": np.percentile(inmb, 97.5)})
    psa = pd.DataFrame(psa)
    out = det.merge(psa, on=["analysis", "point", "p"])
    C.write_csv(out, "r1_window_restatement.csv")

    show = out.copy()
    show["p"] = (100 * show.p).map("{:.3f}%".format)
    C.write_md("\n".join([
        "# 90-day restatement of the 6.6% claims anchor", "",
        "Published percentiles of time to infection among patients infected by day 180, identification "
        "from day 3 (Edmiston 2023, Figure 2). Not a patient-level re-derivation.", "",
        "## Share presenting by day 90", "", C.md_table(derivation.round(6)), "",
        "## Results at the restated risks", "",
        C.md_table(show[["analysis", "point", "p", "inc_cost", "inc_qaly", "inmb_100k", "dominance",
                         "p_ce_100k", "p_cost_saving", "inmb_100k_mean", "inmb_100k_p2_5",
                         "inmb_100k_p97_5"]].round(5)), "",
        "Break-even baseline risk at $100,000 per QALY: "
        f"{100 * thr.loc['depth_061_061', 'breakeven_risk_100k']:.3f}% (base case) and "
        f"{100 * thr.loc['depth_070_095', 'breakeven_risk_100k']:.3f}% (superficial 0.70, deep 0.95)."]),
        "r1_window_summary.md")


if __name__ == "__main__":
    main()
