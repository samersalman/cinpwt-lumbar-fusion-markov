"""
r1_psa.py -- revision-1 probabilistic analyses (10,000 draws).

1. PRIMARY: the 16 inputs of the submitted PSA, draw for draw, plus the cost-attribution
   multiplier as a 17th input: 0.306 + (1.199 - 0.306) x Beta(1.25, 4.75), from a separate
   seeded generator so the other 16 columns are bit-identical to the submitted analysis.
2. SENSITIVITY: multiplier fixed at 0.492. Must equal the submitted outputs.
3. DEPTH: superficial RR 0.70 (0.53-0.92), deep RR 0.95 (0.76-1.18), independent
   median-preserving lognormals from a third seeded generator (Norman 2022, CD009261.pub7);
   multiplier sampled (primary) and fixed.
4. Device price held at $250 (decomposition for the Table 2 footnote).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import inputs as I
import model
import r1_common as C
import run_psa as P

ALPHA, BETA = 1.25, 4.75
SEED_M = [P.SEED, 2]
SEED_DEPTH = [P.SEED, 3]
ANCHOR_REDUCTIONS = (0.10, 0.25, 0.50)

_VARIANTS: dict = {}


def multiplier_draws(n=P.N_ITER):
    m = I.cost.m_ssi_cost
    lo, hi = float(m.low), float(m.high)
    return lo + (hi - lo) * np.random.default_rng(SEED_M).beta(ALPHA, BETA, n)


def depth_rr_draws(n=P.N_ITER):
    rng = np.random.default_rng(SEED_DEPTH)
    out = []
    for d in (C.COCHRANE_SUP, C.COCHRANE_DEEP):
        sd = (np.log(d["hi"]) - np.log(d["lo"])) / P.Z95
        out.append(rng.lognormal(np.log(d["rr"]), sd, n))
    return out[0], out[1]


def build_variants() -> dict:
    """name -> (list of comparator-arm sample dicts, list of ciNPWT-arm samples or None,
    list of ciNPWT-arm RR or None)."""
    base = P.make_samples()["samples"]
    m = multiplier_draws()
    sampled = [dict(s, m_ssi_cost=float(x)) for s, x in zip(base, m)]
    rs, rd = depth_rr_draws()

    def depth(samples):
        a, b, rr = [], [], []
        for s, x, y in zip(samples, rs, rd):
            s = {k: v for k, v in s.items() if k != "rr_cinpwt"}
            r, sb = C.depth_arm_b(float(x), float(y), s)
            a.append(s)
            b.append(sb)
            rr.append(r)
        return a, b, rr

    dev = lambda samples: [dict(s, c_device_cinpwt=250.0) for s in samples]
    return {
        "primary": (sampled, None, None),
        "fixed_multiplier": (base, None, None),
        "depth_070_095": depth(sampled),
        "depth_070_095_fixed_multiplier": depth(base),
        "primary_device250": (dev(sampled), None, None),
        "fixed_multiplier_device250": (dev(base), None, None),
        "depth_070_095_device250": depth(dev(sampled)),
    }


def _init():
    _VARIANTS.update(build_variants())


def _one_point(job):
    name, p = job
    sa, sb, rr = _VARIANTS[name]
    n = len(sa)
    out = np.empty((4, n))
    for j in range(n):
        kw = dict(p_base=float(p), horizon_cycles=P.HORIZON, disc_cost=P.DISC_COST,
                  disc_qaly=P.DISC_QALY, half_cycle=P.HALF_CYCLE)
        a = model.run_arm("A_standard", sample=sa[j], **kw)
        if sb is None:
            b = model.run_arm("B_cinpwt", sample=sa[j], **kw)
        else:
            b = model.run_arm("B_cinpwt", sample=sb[j], rr=rr[j], **kw)
        out[:, j] = (a["cost"], a["qaly"], b["cost"], b["qaly"])
    return out


def sweep(pool, name, p_values, strata_pos):
    t0 = time.time()
    res = list(pool.map(_one_point, [(name, p) for p in p_values]))
    arr = np.stack(res)                                   # (n_p, 4, n_iter)
    arms = {s: {"cost_a": arr[i, 0], "qaly_a": arr[i, 1], "cost_b": arr[i, 2],
                "qaly_b": arr[i, 3]} for s, i in strata_pos.items()}
    print(f"  {name}: {len(p_values)} risk points in {time.time() - t0:.0f}s", flush=True)
    return {"inc_cost": arr[:, 2] - arr[:, 0], "inc_qaly": arr[:, 3] - arr[:, 1], "arms": arms}


def acceptability(sw, p_values):
    rows = []
    for i, p in enumerate(p_values):
        ic, iq = sw["inc_cost"][i], sw["inc_qaly"][i]
        r = {"p": float(p)}
        for w in P.WTP_REPORTED:
            r[f"p_ce_{int(w / 1000)}k"] = float(np.mean(iq * w - ic > 0))
        r["p_cost_saving"] = float(np.mean(ic < 0))
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    idx, p_sub, strata_pos = P.risk_subgrid()
    names3 = list(C.STRATUM_ORDER)
    p3 = np.array([C.STRATA[s] for s in names3])
    pos3 = {s: i for i, s in enumerate(names3)}
    anchors = [(s, r, C.STRATA[s] * (1 - r)) for s in names3 for r in ANCHOR_REDUCTIONS]

    with ProcessPoolExecutor(initializer=_init) as pool:
        full = {n: sweep(pool, n, p_sub, strata_pos)
                for n in ("primary", "fixed_multiplier", "depth_070_095")}
        three = {n: sweep(pool, n, p3, pos3)
                 for n in ("depth_070_095_fixed_multiplier", "primary_device250",
                           "fixed_multiplier_device250", "depth_070_095_device250")}
        sw_anchor = sweep(pool, "primary", np.array([a[2] for a in anchors]), {})

    # ---- summaries ------------------------------------------------------------------- #
    summ, ceac = [], []
    for name, sw, pv, pos in (
            [(n, full[n], p_sub, strata_pos) for n in full]
            + [(n, three[n], p3, pos3) for n in three]):
        d = P.build_summary_csv(sw, pos, pv, P.N_ITER)
        d.insert(0, "analysis", name)
        summ.append(d)
        e = P.build_ceac(sw, pos, pv)
        e.insert(0, "analysis", name)
        ceac.append(e)
    summ, ceac = pd.concat(summ, ignore_index=True), pd.concat(ceac, ignore_index=True)

    acc, cross = [], []
    for name, sw in full.items():
        if not name.startswith("depth"):
            P.build_acceptability(sw, p_sub, P.N_ITER)          # asserts monotonicity
        d = acceptability(sw, p_sub)
        d.insert(0, "analysis", name)
        d["n_iter"] = P.N_ITER
        acc.append(d)
        for col in ("p_ce_50k", "p_ce_100k", "p_ce_150k", "p_cost_saving"):
            for level in (0.50, 0.80, 0.95):
                x = P._crossing(d, col, level)
                cross.append({"analysis": name, "curve": col, "level": level,
                              "risk": np.nan if x is None else x,
                              "max_probability_on_grid": float(d[col].max()),
                              "probability_at_p_min": float(d[col].iloc[0]),
                              "probability_at_p_max": float(d[col].iloc[-1])})
    acc, cross = pd.concat(acc, ignore_index=True), pd.DataFrame(cross)

    # ---- sensitivity must equal the submitted outputs -------------------------------- #
    checks = []

    def same(label, new, old, cols):
        gap = float(np.max(np.abs(new[cols].to_numpy(float) - old[cols].to_numpy(float))))
        checks.append({"check": label, "max_abs_difference": gap, "pass": gap <= 1e-9})

    old = C.read_csv("psa_summary.csv")
    new = summ[summ.analysis == "fixed_multiplier"].reset_index(drop=True)
    same("psa_summary.csv", new, old, [c for c in old.columns if c != "stratum"])
    old = C.read_csv("acceptability_by_risk.csv")
    new = acc[acc.analysis == "fixed_multiplier"].reset_index(drop=True)
    same("acceptability_by_risk.csv", new, old, list(old.columns))
    old = C.read_csv("ceac.csv")
    new = ceac[(ceac.analysis == "fixed_multiplier")].reset_index(drop=True)
    same("ceac.csv", new, old, ["p", "wtp", "p_ciNPWT_ce", "p_standard_ce"])
    sm = P.make_samples()
    old = C.read_csv("psa_iterations.csv")
    it_fixed, _ = P.build_iterations(sm, full["fixed_multiplier"], strata_pos, p_sub)
    same("psa_iterations.csv", it_fixed, old,
         [c for c in old.columns if c not in ("dominance", "quadrant")])

    m = multiplier_draws()
    smm = dict(sm, draws=sm["draws"].assign(m_ssi_cost=m))
    it_new, _ = P.build_iterations(smm, full["primary"], strata_pos, p_sub)
    same("primary draws: other 16 inputs identical to submitted", it_new, old,
         list(sm["draws"].columns))
    checks = pd.DataFrame(checks)
    C.write_csv(checks, "r1_psa_checks.csv")
    assert checks["pass"].all(), checks.to_string()

    C.write_csv(summ, "r1_psa_summary.csv")
    C.write_csv(ceac, "r1_ceac.csv")
    C.write_csv(acc, "r1_acceptability_by_risk.csv")
    C.write_csv(cross, "r1_psa_crossings.csv")
    C.write_csv(it_new, "r1_psa_iterations.csv")

    # depth iterations, all three strata in long form
    rs, rd = depth_rr_draws()
    long = []
    for s in names3:
        i = strata_pos[s]
        long.append(pd.DataFrame({
            "iteration": np.arange(P.N_ITER), "stratum": s, "p": C.STRATA[s],
            "rr_sup": rs, "rr_deep": rd, "m_ssi_cost": m,
            "inc_cost": full["depth_070_095"]["inc_cost"][i],
            "inc_qaly": full["depth_070_095"]["inc_qaly"][i]}))
    C.write_csv(pd.concat(long, ignore_index=True), "r1_psa_depth_iterations.csv")

    # anchor reductions, probabilistic
    d = acceptability(sw_anchor, [a[2] for a in anchors])
    d.insert(0, "reduction", [a[1] for a in anchors])
    d.insert(0, "stratum", [a[0] for a in anchors])
    d["inmb_100k_mean"] = [float(np.mean(1e5 * sw_anchor["inc_qaly"][i] - sw_anchor["inc_cost"][i]))
                           for i in range(len(anchors))]
    C.write_csv(d, "r1_psa_anchor_reductions.csv")

    # distributions of the new inputs
    mult = I.cost.m_ssi_cost
    dist = []
    for name, x, spec in (
            ("m_ssi_cost", m, f"{mult.low} + ({mult.high} - {mult.low}) x Beta({ALPHA}, {BETA})"),
            ("rr_superficial", rs, "lognormal, median 0.70, 95% CI 0.53-0.92"),
            ("rr_deep", rd, "lognormal, median 0.95, 95% CI 0.76-1.18")):
        dist.append({"input": name, "distribution": spec, "mean": x.mean(), "median": np.median(x),
                     "sd": x.std(ddof=1), "p2_5": np.percentile(x, 2.5),
                     "p97_5": np.percentile(x, 97.5), "min": x.min(), "max": x.max(),
                     "share_above_1": float(np.mean(x > 1)),
                     "analytic_mean": (mult.low + (mult.high - mult.low) * ALPHA / (ALPHA + BETA)
                                       if name == "m_ssi_cost" else np.nan)})
    dist = pd.DataFrame(dist)
    C.write_csv(dist, "r1_psa_new_inputs.csv")

    # ---- markdown -------------------------------------------------------------------- #
    money = lambda x: f"-${-x:,.0f}" if x < -0.5 else f"${abs(x):,.0f}"
    t = pd.DataFrame([{
        "analysis": r.analysis, "stratum": r.stratum,
        "inc cost mean (95%)": f"{money(r.inc_cost_mean)} ({money(r.inc_cost_p2_5)} to {money(r.inc_cost_p97_5)})",
        "inc QALY mean (95%)": f"{r.inc_qaly_mean:.5f} ({r.inc_qaly_p2_5:.5f} to {r.inc_qaly_p97_5:.5f})",
        "INMB $100k mean (95%)": f"{money(r.inmb_100k_mean)} ({money(r.inmb_100k_p2_5)} to {money(r.inmb_100k_p97_5)})",
        "P cost-saving": f"{r.p_cost_saving:.4f}", "P CE $50k": f"{r.p_ce_50k:.4f}",
        "P CE $100k": f"{r.p_ce_100k:.4f}", "P CE $150k": f"{r.p_ce_150k:.4f}",
    } for r in summ.itertuples()])
    tc = pd.DataFrame([{
        "analysis": r.analysis, "curve": r.curve, "level": f"{r.level:.0%}",
        "baseline risk": (f"not reached by 15% (max {r.max_probability_on_grid:.3f})"
                          if not np.isfinite(r.risk) else
                          (f"at or below 0.5%" if r.probability_at_p_min >= r.level
                           else f"{100 * r.risk:.2f}%")),
    } for r in cross.itertuples()])
    C.write_md("\n".join([
        "# Revision-1 probabilistic analyses (10,000 draws)", "",
        "primary = submitted 16 inputs plus the sampled attribution multiplier (17 inputs). "
        "fixed_multiplier = the submitted analysis (verified equal). depth_070_095 = separate "
        "superficial and deep relative risks (18 inputs: the pooled RR is replaced by two). "
        "device250 = device price held at $250.", "",
        "## Summary", "", C.md_table(t), "", "## Risk at which probability reaches a level "
        "(61-point grid, linear interpolation)", "", C.md_table(tc), "",
        "## New input distributions", "", C.md_table(dist.round(4)), "",
        "## Equality with submitted outputs", "", C.md_table(checks)]), "r1_psa_summary.md")


if __name__ == "__main__":
    main()
