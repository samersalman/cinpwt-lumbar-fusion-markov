"""
r1_transfer.py -- currency-free break-even surface (E1, E2) and calculator specification.

Definitions (any one currency, same price year):
    C   device acquisition cost per patient
    S   24-month SSI-attributable cost per infection, mix-weighted, undiscounted
    L   willingness to pay per QALY (0 = cost-neutral)
    c = C / S          price ratio
    k = L / S          willingness to pay expressed as a multiple of the SSI cost (per QALY)

Onset counts, SSI costs and SSI QALY losses are all exactly linear in the baseline risk p
and in (1 - RR), so incremental net monetary benefit is

    INMB = p (1 - RR) (kc S + L kq Q) - C
    p*   = c / [ (1 - RR) (kc + k kq Q) ]

Q = undiscounted QALY loss per SSI; kc and kq = factors for 3% discounting, onset timing,
survival to each payment or health-state month and the half-cycle weight on QALYs. They are
computed below from inputs.py without the Markov engine and then validated against it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import inputs as I
import model
import r1_common as C

T = 24


def constants(disc=0.03):
    v = lambda n: float(I.param_by_name(n).value)
    alive = np.ones(T + 1)
    for t in range(T):
        q = I.background_mortality(v("age_start") + t / 12.0, v("frac_male"), t=1.0 / 12.0)
        if t == 0:
            q = 1 - (1 - q) * (1 - v("p_periop_death"))
        alive[t + 1] = alive[t] * (1 - q)
    fd, fs = C.mix()
    w = C.blended_weights()
    df = (1 + disc) ** (-np.arange(T + 1) / 12.0)
    hc = np.ones(T + 1)
    hc[0] = hc[-1] = 0.5
    cost = model.ssi_cost_per_case()
    out = {"deep_fraction": fd}
    for key, name, f, width in (("deep", "deep", fd, 12), ("sup", "superficial", fs, 3)):
        tolls = [v("m_ssi_cost") * float(I.cost_2025(I.param_by_name(f"c_ssi_{key}_{x}")))
                 for x in ("0_6mo", "6_12mo", "12_24mo")]
        S = sum(tolls)
        assert abs(S - cost[name]) < 1e-8
        Q = v(f"du_{key}") * width / 12.0
        disc_cost = sum(w[k] * alive[k + 1] * sum(x * df[k + 1 + off]
                        for x, off in zip(tolls, (0, 6, 12))) for k in range(3))
        disc_q = sum(w[k] * sum(v(f"du_{key}") * alive[t] * hc[t] * df[t] / 12.0
                     for t in range(k + 1, k + 1 + width)) for k in range(3))
        out[f"S_{key}"], out[f"Q_{key}"] = S, Q
        out[f"kc_{key}"], out[f"kq_{key}"] = disc_cost / S, disc_q / Q
    S = fd * out["S_deep"] + fs * out["S_sup"]
    Q = fd * out["Q_deep"] + fs * out["Q_sup"]
    out["S"], out["Q"] = S, Q
    out["kc"] = (fd * out["S_deep"] * out["kc_deep"] + fs * out["S_sup"] * out["kc_sup"]) / S
    out["kq"] = (fd * out["Q_deep"] * out["kq_deep"] + fs * out["Q_sup"] * out["kq_sup"]) / Q
    out["rho_deep"] = out["S_deep"] / S
    out["rho_sup"] = out["S_sup"] / S
    return out


K = constants()


def p_closed(c, rr, k):
    return c / ((1 - rr) * (K["kc"] + k * K["kq"] * K["Q"]))


def p_simple(c, rr, k):
    """No discounting, mortality or half-cycle adjustment (kc = kq = 1)."""
    return c / ((1 - rr) * (1 + k * K["Q"]))


def p_closed_depth(c, rs, rd, k):
    fd = K["deep_fraction"]
    den = (fd * (1 - rd) * (K["rho_deep"] * K["kc_deep"] + k * K["kq_deep"] * K["Q_deep"])
           + (1 - fd) * (1 - rs) * (K["rho_sup"] * K["kc_sup"] + k * K["kq_sup"] * K["Q_sup"]))
    return c / den if den > 0 else np.inf


def p_engine(c, rr, k, scale=1.0):
    """Break-even risk solved on the engine. `scale` re-expresses every money quantity
    (SSI costs, device price, willingness to pay) in a different currency unit."""
    S = K["S"] * scale
    smp = {"m_ssi_cost": float(I.cost.m_ssi_cost) * scale}

    def f(p):
        a, b = model.run_pair(p_base=p, rr=rr, device_cost=c * S, sample=smp)
        return k * S * (b["qaly"] - a["qaly"]) - (b["cost"] - a["cost"])

    return C.solve(f, 1e-9, 1.0)


def p_engine_depth(c, rs, rd, k):
    def f(p):
        a, b = C.depth_pair(p, rs, rd, device_cost=c * K["S"])
        return k * K["S"] * (b["qaly"] - a["qaly"]) - (b["cost"] - a["cost"])

    return C.solve(f, 1e-9, 0.9)


def main() -> None:
    S0 = K["S"]
    k50, k100, k150 = 50_000 / S0, 100_000 / S0, 150_000 / S0
    prices = sorted([0.001, 0.002, 0.003, 0.004, 0.005, 250 / S0, 0.0075, 0.01, 495 / S0,
                     0.015, 830 / S0, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20])
    rrs = [0.40, 0.434, 0.49, 0.50, 0.61, 0.70, 0.76, 0.80, 0.85, 0.90, 0.95]
    wtps = sorted([0.0, 0.5, 1.0, k50, 2.0, k100, 3.0, k150, 5.0])

    rows = []
    for c in prices:
        for rr in rrs:
            for k in wtps:
                pc, pe = p_closed(c, rr, k), p_engine(c, rr, k)
                ok = pc <= 1.0
                assert ok == np.isfinite(pe), (c, rr, k, pc, pe)
                rows.append({
                    "price_ratio": c, "rr": rr, "wtp_ratio": k,
                    "breakeven_risk": pc if ok else np.nan,
                    "breakeven_risk_engine": pe,
                    "rel_error_closed": (pc / pe - 1) if ok else np.nan,
                    "breakeven_risk_simple": p_simple(c, rr, k),
                    "rel_error_simple": (p_simple(c, rr, k) / pe - 1) if ok else np.nan,
                    "attainable": bool(ok),
                    "within_modeled_risk_range": bool(ok and 0.005 <= pc <= 0.15),
                })
    grid = pd.DataFrame(rows)
    C.write_csv(grid, "r1_transfer_grid.csv")

    inv = []
    for scale in (0.05, 0.25, 4.0, 150.0):
        for c in (250 / S0, 0.02, 0.05):
            for rr in (0.434, 0.61, 0.85):
                for k in (0.0, k100):
                    inv.append({"currency_scale": scale, "price_ratio": c, "rr": rr, "wtp_ratio": k,
                                "breakeven_risk": p_engine(c, rr, k, scale),
                                "closed": p_closed(c, rr, k)})
    inv = pd.DataFrame(inv)
    inv["rel_error"] = inv.closed / inv.breakeven_risk - 1
    C.write_csv(inv, "r1_transfer_invariance.csv")

    dep = []
    for key, rs, rd, _ in C.DEPTH_SCENARIOS:
        for c in (0.002, 250 / S0, 495 / S0, 830 / S0, 0.03, 0.05):
            for k in (0.0, 1.0, k100, k150):
                pc, pe = p_closed_depth(c, rs, rd, k), p_engine_depth(c, rs, rd, k)
                ok = pc <= 0.9
                assert ok == np.isfinite(pe), (key, c, k, pc, pe)
                dep.append({"scenario": key, "rr_sup": rs, "rr_deep": rd, "price_ratio": c,
                            "wtp_ratio": k, "breakeven_risk": pc if ok else np.nan,
                            "breakeven_risk_engine": pe,
                            "rel_error_closed": pc / pe - 1 if ok else np.nan})
    dep = pd.DataFrame(dep)
    C.write_csv(dep, "r1_transfer_depth.csv")

    curves = []
    for c in np.logspace(np.log10(0.001), np.log10(0.2), 121):
        for k, klab in ((0.0, "cost_neutral"), (1.0, "ratio_1"), (k100, "us_100k"),
                        (k150, "us_150k")):
            for rr in (0.434, 0.61, 0.76, 0.85):
                curves.append({"price_ratio": c, "wtp_ratio": k, "wtp_label": klab,
                               "effect": f"rr_{rr}", "breakeven_risk": p_closed(c, rr, k)})
            curves.append({"price_ratio": c, "wtp_ratio": k, "wtp_label": klab,
                           "effect": "sup_0.70_deep_0.95",
                           "breakeven_risk": p_closed_depth(c, 0.70, 0.95, k)})
    C.write_csv(pd.DataFrame(curves), "r1_transfer_curves.csv")

    us = []
    for price in (250.0, 495.0, 830.0):
        for k, lab in ((0.0, "cost_neutral"), (k50, "50k"), (k100, "100k"), (k150, "150k")):
            us.append({"device_price_usd": price, "price_ratio": price / S0, "wtp_label": lab,
                       "wtp_ratio": k, "breakeven_risk": p_closed(price / S0, 0.61, k),
                       "breakeven_risk_engine": p_engine(price / S0, 0.61, k),
                       "breakeven_risk_070_095": p_closed_depth(price / S0, 0.70, 0.95, k)})
    us = pd.DataFrame(us)
    C.write_csv(us, "r1_transfer_us_points.csv")

    const = pd.DataFrame([
        ("S_us", S0, "US base weighted 24-month SSI-attributable cost per SSI, 2025 USD, undiscounted"),
        ("c_us", 250 / S0, "US base price ratio (250 / S_us)"),
        ("k_us_100k", k100, "US base willingness-to-pay ratio (100,000 / S_us), per QALY"),
        ("Q", K["Q"], "QALY loss per SSI, undiscounted, mix-weighted"),
        ("kc", K["kc"], "cost factor (discounting, onset timing, survival)"),
        ("kq", K["kq"], "QALY factor (discounting, onset timing, survival, half-cycle)"),
        ("deep_fraction", K["deep_fraction"], "share of SSIs that are deep"),
        ("rho_deep", K["rho_deep"], "deep SSI cost / weighted cost"),
        ("rho_sup", K["rho_sup"], "superficial SSI cost / weighted cost"),
        ("Q_deep", K["Q_deep"], "QALY loss per deep SSI, undiscounted"),
        ("Q_sup", K["Q_sup"], "QALY loss per superficial SSI, undiscounted"),
        ("kc_deep", K["kc_deep"], "cost factor, deep"),
        ("kc_sup", K["kc_sup"], "cost factor, superficial"),
        ("kq_deep", K["kq_deep"], "QALY factor, deep"),
        ("kq_sup", K["kq_sup"], "QALY factor, superficial"),
    ], columns=["name", "value", "description"])
    C.write_csv(const, "r1_calculator_constants.csv")

    # test vectors for the spreadsheet, all evaluated on the engine
    vec = []
    for tid, S, price, L, p, rs, rd in (
            ("us_base_low", S0, 250, 100_000, 0.020, 0.61, 0.61),
            ("us_base_intermediate", S0, 250, 100_000, 0.066, 0.61, 0.61),
            ("us_base_high", S0, 250, 100_000, 0.114, 0.61, 0.61),
            ("us_cost_neutral", S0, 250, 0, 0.066, 0.61, 0.61),
            ("us_depth_070_095", S0, 250, 100_000, 0.066, 0.70, 0.95),
            ("us_list_price_830", S0, 830, 100_000, 0.020, 0.61, 0.61),
            ("synthetic_local_cost_neutral", 10_000.0, 150, 0, 0.030, 0.61, 0.61),
            ("synthetic_local_wtp", 2_000_000.0, 30_000, 5_000_000, 0.030, 0.70, 0.66)):
        scale = S / S0
        smp = {"m_ssi_cost": float(I.cost.m_ssi_cost) * scale}

        def pair(q, S=S, price=price, rs=rs, rd=rd, smp=smp):
            return C.depth_pair(q, rs, rd, sample=smp, device_cost=price)

        def f(q, pair=pair, L=L):
            a, b = pair(q)
            return L * (b["qaly"] - a["qaly"]) - (b["cost"] - a["cost"])

        inmb = f(p)
        a, b = pair(p)
        max_rr = (C.solve(lambda r: (lambda x: L * (x[1]["qaly"] - x[0]["qaly"])
                                     - (x[1]["cost"] - x[0]["cost"]))(
            C.depth_pair(p, r, r, sample=smp, device_cost=price)), 1e-6, 1.0))
        vec.append({"test": tid, "S": S, "C": price, "L": L, "p": p, "rr_sup": rs, "rr_deep": rd,
                    "breakeven_risk": C.solve(f, 1e-9, 0.9),
                    "inc_cost": b["cost"] - a["cost"], "inc_qaly": b["qaly"] - a["qaly"],
                    "inmb": inmb, "max_device_price": price + inmb,
                    "max_uniform_rr": max_rr})
    vec = pd.DataFrame(vec)
    C.write_csv(vec, "r1_calculator_test_vectors.csv")

    att = grid[grid.attainable]
    inrange = grid[grid.within_modeled_risk_range]
    maxerr = att.rel_error_closed.abs().max()
    simple_all = att.rel_error_simple.abs().max()
    simple_in = inrange.rel_error_simple.abs().max()
    stats = pd.DataFrame([
        ("grid_points", len(grid)), ("attainable_points", len(att)),
        ("within_modeled_range_points", len(inrange)),
        ("max_rel_error_closed", maxerr),
        ("max_rel_error_invariance", inv.rel_error.abs().max()),
        ("max_rel_error_depth_closed", dep.rel_error_closed.abs().max()),
        ("max_rel_error_simple_all", simple_all),
        ("max_rel_error_simple_in_range", simple_in),
        ("min_signed_rel_error_simple", att.rel_error_simple.min()),
        ("max_signed_rel_error_simple", att.rel_error_simple.max()),
    ], columns=["name", "value"])
    C.write_csv(stats, "r1_transfer_validation.csv")
    assert maxerr < 1e-8 and inv.rel_error.abs().max() < 1e-8

    ust = C.md_table(pd.DataFrame([{
        "price (USD)": f"{r.device_price_usd:,.0f}", "price ratio": f"{r.price_ratio:.5f}",
        "criterion": r.wtp_label, "WTP ratio": f"{r.wtp_ratio:.3f}",
        "break-even risk, RR 0.61": f"{100 * r.breakeven_risk:.3f}%",
        "break-even risk, 0.70 / 0.95": f"{100 * r.breakeven_risk_070_095:.2f}%"}
        for r in us.itertuples()]))
    slice_ = grid[np.isclose(grid.rr, 0.61)]
    piv = slice_.pivot(index="price_ratio", columns="wtp_ratio", values="breakeven_risk")
    pivt = pd.DataFrame({"price ratio": [f"{i:.5f}" for i in piv.index]})
    for col in piv.columns:
        pivt[f"k={col:.3f}"] = [("not attainable" if not np.isfinite(x) else f"{100 * x:.2f}%")
                                for x in piv[col]]
    C.write_md("\n".join([
        "# Currency-free break-even baseline risk", "",
        "p* = c / [(1 - RR) x (kc + k x kq x Q)]", "",
        f"c = device cost / S; k = willingness to pay per QALY / S; S = weighted 24-month "
        f"SSI-attributable cost per infection (US base ${S0:,.2f}).",
        f"kc = {K['kc']:.8f}, kq = {K['kq']:.8f}, Q = {K['Q']:.6f} QALY.", "",
        "Held fixed: QALY loss per SSI; infection mix (deep 74.5%); the time profile of SSI "
        "payments (their split across months 0-6, 6-12 and 12-24, and between deep and "
        "superficial cost); onset timing within 90 days; 24-month horizon; 3% annual "
        "discounting; age 60, 53.3% male, 2023 US life table and 0.15% perioperative "
        "mortality; no standard-dressing cost difference.", "",
        "## Validation against the Markov engine", "", C.md_table(stats), "",
        "Closed form = formula above. Simple = the same with kc = kq = 1.", "",
        "## US reference points", "", ust, "",
        "## RR 0.61: break-even risk by price ratio and willingness-to-pay ratio", "",
        C.md_table(pivt)]), "r1_transfer_summary.md")

    C.write_md(f"""# Local-input calculator specification (.xlsx)

## User inputs (any single currency, same price year)

| cell name | meaning | US example |
|---|---|---|
| C | net device acquisition cost per patient (plus any added application cost) | 250 |
| S | 24-month SSI-attributable cost per infection borne by the decision maker, weighted over deep and superficial, undiscounted | {S0:.2f} |
| L | willingness to pay per QALY; 0 for the cost-neutral criterion (a hospital under bundled or per-diem/DRG payment that bears infection cost) | 100000 |
| p | local 90-day all-SSI risk without the device (proportion) | 0.066 |
| RR | relative risk with the device (uniform mode) | 0.61 |
| RRs, RRd | superficial and deep relative risk (depth mode) | 0.70, 0.95 |

## Constants (full precision in r1_calculator_constants.csv)

Q = {float(K['Q'])!r}
kc = {float(K['kc'])!r}
kq = {float(K['kq'])!r}
f = {float(K['deep_fraction'])!r}   (deep fraction)
rho_d = {float(K['rho_deep'])!r}
rho_s = {float(K['rho_sup'])!r}
Qd = {float(K['Q_deep'])!r}
Qs = {float(K['Q_sup'])!r}
kcd = {float(K['kc_deep'])!r}
kcs = {float(K['kc_sup'])!r}
kqd = {float(K['kq_deep'])!r}
kqs = {float(K['kq_sup'])!r}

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
""", "r1_calculator_spec.md")

    # check the spec formulas against the engine vectors
    for r in vec.itertuples():
        f = K["deep_fraction"]
        B = (f * (1 - r.rr_deep) * (K["kc_deep"] * K["rho_deep"] * r.S + r.L * K["kq_deep"] * K["Q_deep"])
             + (1 - f) * (1 - r.rr_sup) * (K["kc_sup"] * K["rho_sup"] * r.S + r.L * K["kq_sup"] * K["Q_sup"]))
        assert abs((r.p * B - r.C) / r.inmb - 1) < 1e-8, r.test
        assert abs(r.C / B / r.breakeven_risk - 1) < 1e-8, r.test
        V = K["kc"] * r.S + r.L * K["kq"] * K["Q"]
        assert abs((1 - r.C / (r.p * V)) - r.max_uniform_rr) < 1e-8, r.test
    print("  calculator formulas reproduce all engine test vectors")


if __name__ == "__main__":
    main()
