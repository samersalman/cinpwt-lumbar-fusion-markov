"""
r1_scenarios.py -- anchor-window reductions (R2.3), starting age 45 / 75 (R2.10f),
tranche timing (R2.6), closed-form comparison (R2.7), attribution multiplier arithmetic
(R2.5) and the recount of scenario cells whose INMB sign differs from the base case.
"""

from __future__ import annotations

import pandas as pd

import inputs as I
import model
import r1_common as C

REDUCTIONS = (0.0, 0.10, 0.25, 0.50)
AGES = (45.0, 60.0, 75.0)


def breakeven(wtp, **kw):
    return C.solve(lambda p: C.objective(
        model.incremental(*model.run_pair(p_base=p, **kw)[::-1]), wtp), 1e-6, 0.9)


def row(p, **kw):
    a, b = model.run_pair(p_base=p, **kw)
    inc = model.incremental(b, a, wtp=C.WTP)
    return {"p": p, "inc_cost": inc["inc_cost"], "inc_qaly": inc["inc_qaly"],
            "inmb_50k": 50_000 * inc["inc_qaly"] - inc["inc_cost"], "inmb_100k": inc["inmb"],
            "inmb_150k": 150_000 * inc["inc_qaly"] - inc["inc_cost"],
            "dominance": inc["dominance"]}


def main() -> None:
    # ---- anchors ------------------------------------------------------------------- #
    thr = {w: breakeven(w) for w in C.WTPS}
    rows, need = [], []
    for s in C.STRATUM_ORDER:
        anchor = C.STRATA[s]
        for r in REDUCTIONS:
            rows.append(dict(stratum=s, anchor=anchor, reduction=r, **row(anchor * (1 - r))))
        need.append({"stratum": s, "anchor": anchor,
                     "reduction_to_reach_breakeven_100k": 1 - thr[100_000.0] / anchor,
                     "reduction_to_reach_breakeven_50k": 1 - thr[50_000.0] / anchor,
                     "reduction_to_reach_breakeven_150k": 1 - thr[150_000.0] / anchor,
                     "reduction_to_lose_cost_saving": 1 - thr[0.0] / anchor})
    anch, need = pd.DataFrame(rows), pd.DataFrame(need)
    C.write_csv(anch, "r1_anchor_scenarios.csv")
    C.write_csv(need, "r1_anchor_required_reduction.csv")

    # ---- ages ---------------------------------------------------------------------- #
    age_rows, age_thr = [], []
    for age in AGES:
        smp = {"age_start": age}
        for s in C.STRATUM_ORDER:
            age_rows.append(dict(age=age, stratum=s, **row(C.STRATA[s], sample=smp)))
        t = {"age": age}
        for w, tag in ((0.0, "cost_neutral"), (50_000.0, "50k"), (100_000.0, "100k"),
                       (150_000.0, "150k")):
            t[f"breakeven_risk_{tag}"] = breakeven(w, sample=smp)
        age_thr.append(t)
    ages, age_thr = pd.DataFrame(age_rows), pd.DataFrame(age_thr)
    C.write_csv(ages, "r1_age_scenarios.csv")
    C.write_csv(age_thr, "r1_age_thresholds.csv")

    # ---- sign-change recount ------------------------------------------------------- #
    sc = C.read_csv("scenarios_results.csv")
    sc = sc[sc.stratum.isin(C.STRATUM_ORDER)].copy()
    sc["inmb_100k"] = sc["inmb_100k"].astype(float)
    base = sc[sc.scenario == "basecase"].set_index("stratum")["inmb_100k"]
    cells = [("submitted", r.scenario, r.stratum, r.inmb_100k) for r in sc.itertuples()]
    depth = C.read_csv("r1_depth_scenarios.csv")
    # 0.61/0.61 is the base case; 0.61/1.00 duplicates the submitted superficial-only row
    for r in depth[~depth.scenario.isin(["depth_061_061", "depth_061_100"])].itertuples():
        cells.append(("depth", r.scenario, r.stratum, r.inmb_100k))
    for r in ages[ages.age != 60].itertuples():
        cells.append(("age", f"age_{int(r.age)}", r.stratum, r.inmb_100k))
    for r in anch[anch.reduction > 0].itertuples():
        cells.append(("anchor", f"anchor_minus_{int(round(100 * r.reduction))}", r.stratum,
                      r.inmb_100k))
    cells = pd.DataFrame(cells, columns=["set", "scenario", "stratum", "inmb_100k"])
    cells["sign_differs_from_base"] = [(v > 0) != (base[s] > 0)
                                       for v, s in zip(cells.inmb_100k, cells.stratum)]
    # Table 3C: the submitted panel plus four depth rows (0.59/0.66, 0.70/0.95, 0.61/0.95,
    # 0.70/1.00); 0.70/0.66 (two sources), age and anchor rows are not part of it
    cells["in_table3c"] = (cells.set.isin(["submitted", "depth"])
                           & (cells.scenario != "depth_070_066"))
    C.write_csv(cells, "r1_sign_cells.csv")
    counts = []
    for name, sets in (("submitted panel", ["submitted"]),
                       ("table3c", ["table3c"]),
                       ("submitted + depth", ["submitted", "depth"]),
                       ("submitted + depth + age", ["submitted", "depth", "age"]),
                       ("submitted + depth + age + anchor", ["submitted", "depth", "age", "anchor"])):
        if sets == ["table3c"]:
            d = cells[cells.in_table3c]
        else:
            d = cells[cells.set.isin(sets)]
        counts.append({"panel": name, "scenarios": d.scenario.nunique(), "cells": len(d),
                       "cells_sign_changed": int(d.sign_differs_from_base.sum()),
                       "low": int(d[d.stratum == "low"].sign_differs_from_base.sum()),
                       "intermediate": int(d[d.stratum == "intermediate"].sign_differs_from_base.sum()),
                       "high": int(d[d.stratum == "high"].sign_differs_from_base.sum())})
    counts = pd.DataFrame(counts)
    C.write_csv(counts, "r1_sign_counts.csv")
    t3 = counts.set_index("panel").loc["table3c"]
    assert tuple(int(t3[c]) for c in ("scenarios", "cells", "cells_sign_changed",
                                      "low", "intermediate", "high")) == (27, 81, 12, 8, 2, 2)
    flipped = cells[cells.in_table3c & cells.sign_differs_from_base]
    assert (counts.iloc[0].cells, counts.iloc[0].cells_sign_changed) == (69, 7)

    # ---- tranche timing, closed form, multiplier arithmetic ------------------------- #
    facts = []

    def fact(i, v, d):
        facts.append({"id": i, "value": v, "description": d})

    sched = model.tranches_charged(24)
    fact("latest_charge_cycle", max(t["last_cycle"] for t in sched),
         "latest month at which any SSI payment tranche is charged (onset cycle 3 + 12)")
    k = dict(horizon_cycles=24, half_cycle=False, disc_cost=0.0, disc_qaly=0.0)
    undisc = breakeven(100_000.0, **k)
    cost = model.ssi_cost_per_case()
    fd, fs = C.mix()
    qloss = (fd * float(I.util.du_deep) * I.DEEP_LEN + fs * float(I.util.du_sup) * I.SUP_LEN) / 12
    hand = 250.0 / ((1 - 0.61) * (cost["weighted"] + 100_000.0 * qloss))
    fact("threshold_reporting_basis", thr[100_000.0], "break-even risk, discounted, half-cycle")
    fact("threshold_engine_undiscounted", undisc, "break-even risk, engine, undiscounted, no half-cycle")
    fact("threshold_hand_closed_form", hand, "p* = C / [(1-RR)(SSI cost + WTP x QALY loss)]")
    fact("reldiff_engine_vs_hand_pct", 100 * (undisc / hand - 1), "engine undiscounted vs closed form, % relative")
    fact("reldiff_reporting_vs_engine_undisc_pct", 100 * (thr[100_000.0] / undisc - 1), "discounting effect, % relative")
    fact("reldiff_reporting_vs_hand_pct", 100 * (thr[100_000.0] / hand - 1), "reporting basis vs hand closed form, % relative")
    fact("absdiff_engine_vs_hand_pp", 100 * (undisc - hand), "absolute difference, percentage points")
    fact("qaly_loss_per_ssi_undisc", qloss, "mix-weighted QALY loss per SSI, undiscounted")
    fact("ssi_cost_weighted_matched_2025", cost["weighted"], "weighted 24-month SSI payment x 0.492, 2025 USD")
    fact("ssi_cost_deep_matched_2025", cost["deep"], "deep SSI 24-month payment x 0.492, 2025 USD")
    fact("ssi_cost_sup_matched_2025", cost["superficial"], "superficial SSI 24-month payment x 0.492, 2025 USD")

    cpi = pd.read_csv(f"{C.THIS_DIR}/data/cpi_medical.csv", comment="#").set_index("year")
    c13 = float(cpi.loc[2013].iloc[0])
    c19 = float(cpi.loc[2019].iloc[0])
    c25 = float(I.cost_2025(I.cost.c_ssi_deep_0_6mo, 1.0))
    infected, uninfected = 35_432, 14_992          # Pennington 2019 Table 3, direct cost, 2013 USD
    incr19 = (infected - uninfected) * c19 / c13
    den = float(I.cost.c_ssi_deep_0_6mo_mcr.value)  # Edmiston Medicare deep 0-6 mo, 2019 USD
    w19 = cost["weighted"] / float(I.cost.m_ssi_cost) / c25
    fact("penn_increment_2013", infected - uninfected, "Pennington matched direct-cost increment, 2013 USD (35,432 - 14,992)")
    fact("cpi_2013", c13, "BLS medical-care CPI 2013 annual average")
    fact("cpi_2019", c19, "BLS medical-care CPI 2019 annual average")
    fact("penn_increment_2019", incr19, "matched increment, 2019 USD")
    fact("edmiston_mcr_deep_0_6_2019", den, "denominator: Edmiston MEDICARE deep SSI 0-6 month increment, 2019 USD")
    fact("attribution_ratio", incr19 / den, "matched / all-cause ratio (multiplier 0.492)")
    fact("weighted_24mo_2019", w19, "weighted 24-month commercial all-cause increment per SSI, 2019 USD")
    fact("weighted_24mo_2025", w19 * c25, "same, 2025 USD")
    fact("inflation_2019_2025", c25, "price factor 2019 to 2025 used by the model")
    fact("multiplier_low_derived", incr19 / w19, "range low = matched increment / weighted 24-month increment")
    fact("multiplier_high_derived", float(I.cost.c_ssi_deep_0_6mo.value + I.cost.c_ssi_deep_6_12mo.value
                                          + I.cost.c_ssi_deep_12_24mo.value) / w19,
         "range high = deep 24-month increment / weighted")
    # Mueller 2026 comparator: neither break-even rate is printed in that paper; both follow
    # from its cost-offset equation at its own inputs (full text read by the source-verification
    # task): 70% effectiveness, $18,899 per SSI (90 days), universal use, 2023 list prices.
    m_eff, m_cost = 0.70, 18_899.0
    swept = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0)          # per cent
    fact("mueller_effectiveness", m_eff, "Mueller 2026 base effectiveness")
    fact("mueller_ssi_cost", m_cost, "Mueller 2026 cost per SSI, USD")
    fact("mueller_n_swept_rates", len(swept), "number of SSI rates Mueller 2026 tabulates")
    fact("mueller_swept_rate_min_pct", min(swept), "lowest tabulated SSI rate, %")
    fact("mueller_swept_rate_max_pct", max(swept), "highest tabulated SSI rate, %")
    for price, printed in ((495.0, 0.0374), (830.0, 0.0627)):
        p_m = price / (m_eff * m_cost)
        assert abs(p_m - printed) < 5e-5
        fact(f"threshold_mueller_derived_{int(price)}", p_m,
             f"DERIVED, not printed by Mueller: {price:.0f} / ({m_eff} x {m_cost:.0f})")

    facts = pd.DataFrame(facts)
    C.write_csv(facts, "r1_facts.csv")

    # cross-check against the pair published by validation.py
    assert abs(100 * undisc - 1.2194) < 5e-4 and abs(100 * hand - 1.2154) < 5e-4
    assert abs(incr19 / den - float(I.cost.m_ssi_cost)) < 5e-4

    pct = lambda x: f"{100 * x:.1f}%"
    C.write_md("\n".join([
        "# Anchor-window, age and verification analyses", "",
        "## Break-even thresholds and anchors", "",
        "Each threshold solves incremental net monetary benefit = 0 for the baseline risk itself. "
        "The anchors 2.0%, 6.6% and 11.4% are points at which results are read off that axis; no "
        "anchor enters the solution. A window mismatch therefore moves where a stratum sits "
        "relative to a threshold, not the threshold.", "",
        "## Reduction each anchor needs to reach break-even", "",
        C.md_table(pd.DataFrame([{
            "stratum": r.stratum, "anchor": pct(r.anchor),
            "to break-even $100k": pct(r.reduction_to_reach_breakeven_100k),
            "$50k": pct(r.reduction_to_reach_breakeven_50k),
            "$150k": pct(r.reduction_to_reach_breakeven_150k),
            "to lose cost saving": pct(r.reduction_to_lose_cost_saving)} for r in need.itertuples()])), "",
        "## Anchors reduced", "",
        C.md_table(pd.DataFrame([{
            "stratum": r.stratum, "reduction": pct(r.reduction), "risk": f"{100 * r.p:.2f}%",
            "inc cost": f"{r.inc_cost:,.2f}", "inc QALY": f"{r.inc_qaly:.6f}",
            "INMB $100k": f"{r.inmb_100k:,.2f}", "dominance": r.dominance} for r in anch.itertuples()])), "",
        "## Starting age", "", C.md_table(ages.round(6)), "", C.md_table(age_thr.round(7)), "",
        "## Scenario-stratum cells whose INMB sign differs from the base case", "",
        "Panel table3c (the Table 3C decision) adds 0.59/0.66, 0.70/0.95, 0.61/0.95 and 0.70/1.00 "
        "to the submitted scenarios. The other depth panels also keep 0.70/0.66. 0.61/0.61 is the "
        "base case and 0.61/1.00 equals the existing superficial-only row.", "", C.md_table(counts), "",
        "Table 3C cells whose sign differs from the base case:", "",
        C.md_table(flipped[["scenario", "stratum", "inmb_100k"]].round(2)), "",
        "## Verification facts", "", C.md_table(facts)]), "r1_scenarios_summary.md")


if __name__ == "__main__":
    main()
