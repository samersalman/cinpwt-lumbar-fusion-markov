"""
r1_ledger.py -- results/r1_number_ledger.csv: every number the revised manuscript, tables,
legends or letter might quote, with its unrounded value and producing script.
"""

from __future__ import annotations

import numpy as np

import pandas as pd

import inputs as I
import model
import r1_common as C
import run_psa as P

rows: list[dict] = []


def add(i, x, kind, script, desc):
    x = float(x)
    if not np.isfinite(x):
        shown = "not attained"
    elif kind == "usd":
        shown = f"-${-x:,.0f}" if x <= -0.5 else f"${abs(x):,.0f}"
    elif kind == "pct":                      # proportion shown as percent, 3 dp
        shown = f"{100 * x:.3f}%"
    elif kind == "pct2":
        shown = f"{100 * x:.2f}%"
    elif kind == "pct1":
        shown = f"{100 * x:.1f}%"
    elif kind == "prob":
        shown = f"{x:.4f}"
    elif kind == "qaly":
        shown = f"{x:.5f}"
    elif kind == "rr":
        shown = f"{x:.3f}"
    elif kind == "int":
        shown = f"{int(round(x))}"
    else:
        shown = f"{x:.6g}"
    rows.append({"id": i, "value": shown, "unrounded": repr(x) if np.isfinite(x) else "",
                 "script": script, "description": desc})


def main() -> None:
    # ---- submitted deterministic results (unchanged) --------------------------------- #
    for s in C.STRATUM_ORDER:
        a, b = model.run_pair(p_base=C.STRATA[s])
        inc = model.incremental(b, a)
        add(f"base.{s}.inc_cost", inc["inc_cost"], "usd", "run_basecase.py", f"base-case incremental cost, {s}")
        add(f"base.{s}.inc_qaly", inc["inc_qaly"], "qaly", "run_basecase.py", f"base-case incremental QALYs, {s}")
        add(f"base.{s}.inmb_100k", inc["inmb"], "usd", "run_basecase.py", f"base-case INMB at $100k, {s}")

    # ---- depth ------------------------------------------------------------------------ #
    f = "r1_depth.py"
    for r in C.read_csv("r1_depth_thresholds.csv").itertuples():
        k = r.scenario
        add(f"{k}.rr_blended", r.rr_blended, "rr", f, f"{r.label}: mix-weighted RR")
        for tag in ("cost_neutral", "50k", "100k", "150k"):
            add(f"{k}.breakeven_risk_{tag}", getattr(r, f"breakeven_risk_{tag}"), "pct", f,
                f"{r.label}: break-even baseline risk, {tag}")
            add(f"{k}.breakeven_risk_uniform_blended_{tag}",
                getattr(r, f"breakeven_risk_uniform_blended_{tag}"), "pct", f,
                f"{r.label}: break-even risk if the blended RR is applied uniformly, {tag}")
    for r in C.read_csv("r1_depth_scenarios.csv").itertuples():
        k = f"{r.scenario}.{r.stratum}"
        for col, kind in (("cost_cinpwt", "usd"), ("inc_cost", "usd"), ("inc_qaly", "qaly"),
                          ("inmb_50k", "usd"), ("inmb_100k", "usd"), ("inmb_150k", "usd"),
                          ("icer", "usd"), ("max_device_price_100k", "usd"),
                          ("ssi_prevented_per_1000", "num"), ("deep_prevented_per_1000", "num"),
                          ("superficial_prevented_per_1000", "num"),
                          ("uniform_blended_inmb_100k", "usd")):
            v = getattr(r, col)
            if col == "icer" and not np.isfinite(v):
                continue
            add(f"{k}.{col}", v, kind, f, f"{r.label}, {r.stratum}: {col}")
    for r in C.read_csv("r1_depth_max_deep_rr.csv").itertuples():
        add(f"maxdeeprr.sup{int(round(100 * r.rr_sup)):03d}.{r.stratum}.{r.criterion}", r.max_deep_rr,
            "rr", f, f"weakest deep RR still cost-effective, superficial RR {r.rr_sup}, {r.stratum}, {r.criterion}")

    # ---- PSA -------------------------------------------------------------------------- #
    f = "r1_psa.py"
    n16 = len(P.classify_params()["sampled"])
    for i, v, d in (("psa.n_iter", P.N_ITER, "draws"), ("psa.n_inputs_submitted", n16, "inputs sampled, submitted"),
                    ("psa.n_inputs_primary", n16 + 1, "inputs sampled, primary (plus multiplier)"),
                    ("psa.n_inputs_depth", n16 + 2, "inputs sampled, depth analysis"),
                    ("psa.n_risk_points", len(P.risk_subgrid()[0]), "risk points on the acceptability curve")):
        add(i, v, "int", f, d)
    add("mult.alpha", 1.25, "num", f, "beta shape alpha for the multiplier")
    add("mult.beta", 4.75, "num", f, "beta shape beta for the multiplier")
    add("mult.low", I.cost.m_ssi_cost.low, "rr", f, "multiplier distribution lower bound")
    add("mult.high", I.cost.m_ssi_cost.high, "rr", f, "multiplier distribution upper bound")
    for r in C.read_csv("r1_psa_new_inputs.csv").itertuples():
        for col in ("mean", "median", "p2_5", "p97_5", "share_above_1", "analytic_mean"):
            v = getattr(r, col)
            if np.isfinite(v):
                add(f"draws.{r.input}.{col}", v, "prob", f, f"{r.input} draws: {col} ({r.distribution})")
    for d, nm in ((C.COCHRANE_SUP, "sup"), (C.COCHRANE_DEEP, "deep")):
        for col, kind in (("rr", "num"), ("lo", "num"), ("hi", "num"), ("studies", "int"), ("n", "int"), ("i2", "int")):
            add(f"cochrane.{nm}.{col}", d[col], kind, "r1_common.py",
                f"Norman 2022 CD009261.pub7, {nm} SSI: {col} (read from PMC9040710)")
    for r in C.read_csv("r1_psa_summary.csv").itertuples():
        k = f"psa.{r.analysis}.{r.stratum}"
        for col, kind in (
                [(f"inc_cost_{x}", "usd") for x in ("mean", "p2_5", "p97_5")]
                + [(f"inc_qaly_{x}", "qaly") for x in ("mean", "p2_5", "p97_5")]
                + [(f"inmb_{w}_{x}", "usd") for w in ("50k", "100k", "150k") for x in ("mean", "p2_5", "p97_5")]
                + [(c, "prob") for c in ("p_cost_saving", "p_ce_50k", "p_ce_100k", "p_ce_150k",
                                         "p_dominant", "p_dominated")]):
            add(f"{k}.{col}", getattr(r, col), kind, f, f"PSA {r.analysis}, {r.stratum}: {col}")
    for r in C.read_csv("r1_psa_crossings.csv").itertuples():
        add(f"psa.{r.analysis}.cross.{r.curve}.{int(round(100 * r.level))}", r.risk, "pct2", f,
            f"PSA {r.analysis}: baseline risk at which {r.curve} reaches {r.level:.0%}")
    for a, d in C.read_csv("r1_acceptability_by_risk.csv").groupby("analysis"):
        add(f"psa.{a}.max_p_ce_100k_on_grid", d.p_ce_100k.max(), "prob", f,
            f"PSA {a}: highest P(CE at $100k) over 0.5-15% risk")
    for r in C.read_csv("r1_psa_anchor_reductions.csv").itertuples():
        k = f"psa.anchor.{r.stratum}.minus{int(round(100 * r.reduction))}"
        add(f"{k}.p_ce_100k", r.p_ce_100k, "prob", f, "primary PSA at reduced anchor: P(CE) at $100k")
        add(f"{k}.inmb_100k_mean", r.inmb_100k_mean, "usd", f, "primary PSA at reduced anchor: mean INMB")

    # ---- anchors, ages, counts, facts ------------------------------------------------- #
    f = "r1_scenarios.py"
    for r in C.read_csv("r1_anchor_scenarios.csv").itertuples():
        k = f"anchor.{r.stratum}.minus{int(round(100 * r.reduction))}"
        for col, kind in (("p", "pct2"), ("inc_cost", "usd"), ("inc_qaly", "qaly"), ("inmb_100k", "usd")):
            add(f"{k}.{col}", getattr(r, col), kind, f, f"anchor {r.stratum} reduced {r.reduction:.0%}: {col}")
    for r in C.read_csv("r1_anchor_required_reduction.csv").itertuples():
        for col in ("reduction_to_reach_breakeven_100k", "reduction_to_reach_breakeven_50k",
                    "reduction_to_reach_breakeven_150k", "reduction_to_lose_cost_saving"):
            add(f"anchor.{r.stratum}.{col}", getattr(r, col), "pct1", f, f"{r.stratum} anchor: {col}")
    for r in C.read_csv("r1_age_scenarios.csv").itertuples():
        k = f"age{int(r.age)}.{r.stratum}"
        for col, kind in (("inc_cost", "usd"), ("inc_qaly", "qaly"), ("inmb_100k", "usd")):
            add(f"{k}.{col}", getattr(r, col), kind, f, f"starting age {int(r.age)}, {r.stratum}: {col}")
    for r in C.read_csv("r1_age_thresholds.csv").itertuples():
        for tag in ("cost_neutral", "50k", "100k", "150k"):
            add(f"age{int(r.age)}.breakeven_risk_{tag}", getattr(r, f"breakeven_risk_{tag}"), "pct", f,
                f"starting age {int(r.age)}: break-even risk, {tag}")
    for r in C.read_csv("r1_sign_counts.csv").itertuples():
        k = "signs." + r.panel.replace(" ", "").replace("+", "_").replace("/", "_")
        for col in ("scenarios", "cells", "cells_sign_changed", "low", "intermediate", "high"):
            add(f"{k}.{col}", getattr(r, col), "int", f, f"INMB sign recount, {r.panel}: {col}")
    t3 = C.read_csv("r1_sign_cells.csv")
    for r in t3[t3.in_table3c & t3.sign_differs_from_base].itertuples():
        add(f"signs.table3c.flip.{r.scenario}.{r.stratum}", r.inmb_100k, "usd", f,
            f"Table 3C cell with INMB sign differing from base case: {r.scenario}, {r.stratum}")
    kinds = {"threshold": "pct", "reldiff": "num", "absdiff": "num"}
    for r in C.read_csv("r1_facts.csv").itertuples():
        add(f"fact.{r.id}", r.value, kinds.get(r.id.split("_")[0], "num"), f, r.description)

    f = "r1_window.py"
    for r in C.read_csv("r1_window_derivation.csv").itertuples():
        add(f"window.{r.quantity}", r.value, "pct1", f, f"90-day restatement: {r.arithmetic}")
    for r in C.read_csv("r1_window_restatement.csv").itertuples():
        k = f"window.{r.analysis}.{r.point}"
        for col, kind in (("p", "pct2"), ("inc_cost", "usd"), ("inc_qaly", "qaly"), ("inmb_100k", "usd"),
                          ("p_ce_100k", "pct1"), ("p_cost_saving", "pct1"), ("inmb_100k_mean", "usd"),
                          ("inmb_100k_p2_5", "usd"), ("inmb_100k_p97_5", "usd")):
            add(f"{k}.{col}", getattr(r, col), kind, f, f"6.6% anchor restated to 90 days, {r.analysis}, {r.point}: {col}")

    # ---- transferability -------------------------------------------------------------- #
    f = "r1_transfer.py"
    for r in C.read_csv("r1_calculator_constants.csv").itertuples():
        add(f"calc.{r.name}", r.value, "num", f, r.description)
    for r in C.read_csv("r1_transfer_validation.csv").itertuples():
        add(f"transfer.{r.name}", r.value, "num", f, f"grid validation: {r.name}")
    for r in C.read_csv("r1_transfer_us_points.csv").itertuples():
        k = f"transfer.us.price{int(r.device_price_usd)}.{r.wtp_label}"
        add(f"{k}.price_ratio", r.price_ratio, "num", f, "device price / weighted SSI cost")
        add(f"{k}.wtp_ratio", r.wtp_ratio, "num", f, "WTP / weighted SSI cost")
        add(f"{k}.breakeven_risk", r.breakeven_risk, "pct", f, "break-even risk, RR 0.61")
        add(f"{k}.breakeven_risk_070_095", r.breakeven_risk_070_095, "pct", f, "break-even risk, RR 0.70 / 0.95")
    g = C.read_csv("r1_transfer_grid.csv")
    g = g[np.isclose(g.rr, 0.61)]
    for r in g.itertuples():
        if round(r.price_ratio, 4) in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1) and \
                (r.wtp_ratio == 0 or abs(r.wtp_ratio - 1) < 1e-9 or abs(r.wtp_ratio - 3) < 1e-9):
            add(f"transfer.grid.c{r.price_ratio:g}.k{r.wtp_ratio:g}.rr061", r.breakeven_risk, "pct2", f,
                "break-even risk on the currency-free grid, RR 0.61")

    df = pd.DataFrame(rows)
    dup = df[df.id.duplicated()]
    assert dup.empty, dup.id.tolist()[:10]
    C.write_csv(df, "r1_number_ledger.csv")


if __name__ == "__main__":
    main()
