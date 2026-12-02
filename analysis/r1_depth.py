"""
r1_depth.py -- depth-specific effectiveness (comments E3, R1.1, R2.4).

Outputs: r1_depth_scenarios.csv (per scenario x stratum), r1_depth_thresholds.csv
(break-even risks), r1_depth_max_deep_rr.csv, r1_depth_curve.csv (figure data),
r1_depth_summary.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import model
import r1_common as C

P_LO, P_HI = 1e-6, 0.9
CRITERIA = {0.0: "cost_neutral", 50_000.0: "50k", 100_000.0: "100k", 150_000.0: "150k"}


def breakeven_risk(rs, rd, wtp):
    return C.solve(lambda p: C.objective(C.depth_inc(p, rs, rd)[2], wtp), P_LO, P_HI)


def breakeven_risk_uniform(rr, wtp):
    return C.solve(lambda p: C.objective(
        model.incremental(*model.run_pair(p_base=p, rr=rr)[::-1]), wtp), P_LO, P_HI)


def max_deep_rr(p, rs, wtp):
    return C.solve(lambda rd: C.objective(C.depth_inc(p, rs, rd)[2], wtp), 1e-6, 1.1)


def main() -> None:
    fd, fs = C.mix()
    scen, thr = [], []
    for key, rs, rd, label in C.DEPTH_SCENARIOS:
        blended = fs * rs + fd * rd
        t = {"scenario": key, "label": label, "rr_sup": rs, "rr_deep": rd, "rr_blended": blended}
        for w, tag in CRITERIA.items():
            t[f"breakeven_risk_{tag}"] = breakeven_risk(rs, rd, w)
            t[f"breakeven_risk_uniform_blended_{tag}"] = breakeven_risk_uniform(blended, w)
        thr.append(t)
        for s in C.STRATUM_ORDER:
            p = C.STRATA[s]
            a, b, inc = C.depth_inc(p, rs, rd)
            ua, ub = model.run_pair(p_base=p, rr=blended)
            u = model.incremental(ub, ua)
            scen.append({
                "scenario": key, "label": label, "stratum": s, "p": p, "rr_sup": rs,
                "rr_deep": rd, "rr_blended": blended,
                "cost_standard": a["cost"], "cost_cinpwt": b["cost"],
                "qaly_standard": a["qaly"], "qaly_cinpwt": b["qaly"],
                "inc_cost": inc["inc_cost"], "inc_qaly": inc["inc_qaly"], "icer": inc["icer"],
                "inmb_50k": 50_000 * inc["inc_qaly"] - inc["inc_cost"],
                "inmb_100k": inc["inmb"],
                "inmb_150k": 150_000 * inc["inc_qaly"] - inc["inc_cost"],
                "dominance": inc["dominance"],
                "max_device_price_100k": b["device_cost_used"] + inc["inmb"],
                "ssi_prevented_per_1000": 1000 * (a["n_ssi"] - b["n_ssi"]),
                "deep_prevented_per_1000": 1000 * (a["n_ssi_deep"] - b["n_ssi_deep"]),
                "superficial_prevented_per_1000":
                    1000 * (a["n_ssi_superficial"] - b["n_ssi_superficial"]),
                "uniform_blended_inc_cost": u["inc_cost"],
                "uniform_blended_inc_qaly": u["inc_qaly"],
                "uniform_blended_inmb_100k": u["inmb"],
            })
    scen, thr = pd.DataFrame(scen), pd.DataFrame(thr)
    C.write_csv(scen, "r1_depth_scenarios.csv")
    C.write_csv(thr, "r1_depth_thresholds.csv")

    mx = []
    for rs in (0.70, 0.61, 0.59):
        for s in C.STRATUM_ORDER:
            p = C.STRATA[s]
            for w, tag in CRITERIA.items():
                rd = max_deep_rr(p, rs, w)
                mx.append({"rr_sup": rs, "stratum": s, "p": p, "criterion": tag,
                           "max_deep_rr": rd, "blended_rr_at_max": fs * rs + fd * rd})
    mx = pd.DataFrame(mx)
    C.write_csv(mx, "r1_depth_max_deep_rr.csv")

    curve = []
    for rs in (0.59, 0.61, 0.70):
        for rd in np.round(np.arange(0.40, 1.2000001, 0.01), 2):
            row = {"rr_sup": rs, "rr_deep": float(rd), "rr_blended": fs * rs + fd * rd,
                   "breakeven_risk_100k": breakeven_risk(rs, rd, 100_000.0),
                   "breakeven_risk_cost_neutral": breakeven_risk(rs, rd, 0.0)}
            for s in C.STRATUM_ORDER:
                row[f"inmb_100k_{s}"] = C.depth_inc(C.STRATA[s], rs, rd)[2]["inmb"]
            curve.append(row)
    C.write_csv(pd.DataFrame(curve), "r1_depth_curve.csv")

    # ---- summary -------------------------------------------------------------------- #
    pc = lambda x: "none up to 90%" if not np.isfinite(x) else f"{100 * x:.3f}%"
    t1 = pd.DataFrame([{
        "RR sup / deep": f"{r.rr_sup:.2f} / {r.rr_deep:.2f}",
        "blended RR": f"{r.rr_blended:.4f}",
        "break-even $100k": pc(r.breakeven_risk_100k),
        "$50k": pc(r.breakeven_risk_50k), "$150k": pc(r.breakeven_risk_150k),
        "cost-neutral": pc(r.breakeven_risk_cost_neutral),
        "uniform blended RR, $100k": pc(r.breakeven_risk_uniform_blended_100k),
    } for r in thr.itertuples()])
    t2 = pd.DataFrame([{
        "RR sup / deep": f"{r.rr_sup:.2f} / {r.rr_deep:.2f}", "stratum": r.stratum,
        "inc cost": f"{r.inc_cost:,.2f}", "inc QALY": f"{r.inc_qaly:.6f}",
        "INMB $100k": f"{r.inmb_100k:,.2f}", "dominance": r.dominance,
        "uniform blended INMB": f"{r.uniform_blended_inmb_100k:,.2f}",
    } for r in scen.itertuples()])
    t3 = pd.DataFrame([{
        "RR sup": f"{r.rr_sup:.2f}", "stratum": r.stratum, "criterion": r.criterion,
        "max deep RR": f"{r.max_deep_rr:.4f}",
    } for r in mx.itertuples()])
    C.write_md("\n".join([
        "# Depth-specific effectiveness", "",
        f"Infection mix: deep {fd:.3f}, superficial {fs:.3f}. Base case otherwise "
        "(device $250, 24 months, 3% discounting, matched-cost multiplier 0.492).", "",
        f"Superficial RR 0.70 (95% CI {C.COCHRANE_SUP['lo']:.2f}-{C.COCHRANE_SUP['hi']:.2f}) and "
        f"deep RR 0.95 (95% CI {C.COCHRANE_DEEP['lo']:.2f}-{C.COCHRANE_DEEP['hi']:.2f}): Norman 2022, "
        "CD009261.pub7, exploratory analysis by SSI type. The 0.59 / 0.66 pair is Patel 2026 "
        "(current ref 11), verified from the abstract by the source-verification task; "
        "0.70 / 0.66 combines two sources.", "",
        "## Break-even baseline 90-day SSI risk", "", C.md_table(t1), "",
        "The uniform-blended column applies the single mix-weighted RR to all SSI, which keeps "
        "the share of prevented infections that are deep at the comparator value. It therefore "
        "overstates value when the deep effect is the weaker one.", "",
        "## Per stratum", "", C.md_table(t2), "",
        "## Weakest deep-SSI relative risk still cost-effective", "", C.md_table(t3)]),
        "r1_depth_summary.md")


if __name__ == "__main__":
    main()
