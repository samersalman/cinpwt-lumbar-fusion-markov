"""
r1_checks.py -- gates that must pass before any revision analysis is used.

1. The numbers printed in the submitted manuscript and Tables 2-3 reproduce from the engine.
2. Depth emulation with RR_sup = RR_deep = 0.61 equals the base case.
3. Depth emulation equals a direct cohort calculation that does not use model.py.
Exits non-zero on any failure.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import inputs as I
import model
import r1_common as C

rows = []


def check(cid, group, description, got, expected, tol):
    ok = bool(abs(float(got) - float(expected)) <= tol)
    rows.append({"check": cid, "group": group, "description": description,
                 "computed": float(got), "expected": float(expected), "tolerance": tol,
                 "pass": ok})


def main() -> int:
    # ---- 1. submitted numbers ------------------------------------------------------- #
    sub = {"low": (94, 0.00061, 155, 405, 0.759, -209, 0.7481),
           "intermediate": (886, 0.00200, 1086, 1336, 0.927, -115, 0.9980),
           "high": (1712, 0.00346, 2057, 2307, 0.958, -18, 0.9998)}
    psa = C.read_csv("psa_summary.csv").set_index("stratum")
    sc = C.read_csv("scenarios_results.csv")
    for s in C.STRATUM_ORDER:
        p = C.STRATA[s]
        savings, dq, inmb, price, rr_star, sup_only, pce = sub[s]
        a, b = model.run_pair(p_base=p)
        inc = model.incremental(b, a, wtp=C.WTP)
        check(f"S_savings_{s}", "submitted", f"savings per patient, {s}", -inc["inc_cost"], savings, 0.5)
        check(f"S_dq_{s}", "submitted", f"QALY gain, {s}", inc["inc_qaly"], dq, 5e-6)
        check(f"S_inmb_{s}", "submitted", f"INMB at $100k, {s}", inc["inmb"], inmb, 0.5)
        check(f"S_price_{s}", "submitted", f"break-even device price, {s}",
              250 + inc["inmb"], price, 0.5)
        got_rr = C.solve(lambda r: model.incremental(
            *model.run_pair(p_base=p, rr=r)[::-1], wtp=C.WTP)["inmb"], 0.4, 0.9999)
        check(f"S_rr_{s}", "submitted", f"break-even RR, {s}", got_rr, rr_star, 5e-4)
        row = sc[(sc.scenario == "effect_superficial_only") & (sc.stratum == s)].iloc[0]
        check(f"S_suponly_{s}", "submitted", f"superficial-only INMB (committed CSV), {s}",
              row.inmb_100k, sup_only, 0.5)
        check(f"S_pce_{s}", "submitted", f"P(cost-effective) at $100k (committed CSV), {s}",
              psa.loc[s, "p_ce_100k"], pce, 5e-5)
    for wtp, target in ((0.0, 1.453), (50_000.0, 1.335), (100_000.0, 1.235), (150_000.0, 1.149)):
        p_star = C.solve(lambda p: C.objective(
            model.incremental(*model.run_pair(p_base=p)[::-1]), wtp), 1e-4, 0.5)
        check(f"S_thr_{int(wtp/1000)}k", "submitted", f"break-even risk (%) at WTP {wtp:,.0f}",
              100 * p_star, target, 5e-4)
    a, b = model.run_pair(p_base=0.066)
    inc = model.incremental(b, a)
    check("S_budget", "submitted", "net payer savings, 1,000 intermediate-risk patients",
          -1000 * inc["inc_cost"], 885715, 0.5)

    # ---- 2. depth emulation, equal effects = base case ------------------------------ #
    for s in C.STRATUM_ORDER:
        p = C.STRATA[s]
        a0, b0 = model.run_pair(p_base=p)
        a1, b1 = C.depth_pair(p, 0.61, 0.61)
        for key in ("cost", "qaly", "n_ssi", "n_ssi_deep"):
            check(f"E_equal_{key}_{s}", "equal_effect", f"RR 0.61/0.61 ciNPWT-arm {key}, {s}",
                  b1[key], b0[key], 1e-9)
            check(f"E_equalA_{key}_{s}", "equal_effect", f"comparator-arm {key} unchanged, {s}",
                  a1[key], a0[key], 1e-12)

    # ---- 3. depth emulation = direct calculation ------------------------------------ #
    for key, rs, rd, _ in C.DEPTH_SCENARIOS:
        for s in C.STRATUM_ORDER:
            p = C.STRATA[s]
            a, b, inc = C.depth_inc(p, rs, rd)
            dc, dq, _arms = C.direct_depth(p, rs, rd)
            check(f"D_cost_{key}_{s}", "direct", "incremental cost, emulation vs direct",
                  inc["inc_cost"], dc, 1e-8)
            check(f"D_qaly_{key}_{s}", "direct", "incremental QALY, emulation vs direct",
                  inc["inc_qaly"], dq, 1e-12)
            # per-depth onset counts are exactly RR x comparator
            check(f"D_ndeep_{key}_{s}", "direct", "deep onsets ciNPWT = RR_deep x comparator",
                  b["n_ssi_deep"], rd * a["n_ssi_deep"], 1e-12)
            check(f"D_nsup_{key}_{s}", "direct", "superficial onsets ciNPWT = RR_sup x comparator",
                  b["n_ssi_superficial"], rs * a["n_ssi_superficial"], 1e-12)

    df = pd.DataFrame(rows)
    C.write_csv(df, "r1_checks.csv")

    # ---- effect of the timing correction (informational) ---------------------------- #
    cmp_rows = []
    for key, rs, rd, _ in C.DEPTH_SCENARIOS:
        for s in C.STRATUM_ORDER:
            p = C.STRATA[s]
            exact = C.depth_inc(p, rs, rd)[2]["inmb"]
            simple = C.depth_inc(p, rs, rd, exact_timing=False)[2]["inmb"]
            cmp_rows.append({"scenario": key, "stratum": s, "inmb_exact": exact,
                             "inmb_mix_override_only": simple, "difference": simple - exact})
    cmp = pd.DataFrame(cmp_rows)
    C.write_csv(cmp, "r1_depth_timing_check.csv")

    n_fail = int((~df["pass"]).sum())
    summary = df.groupby("group")["pass"].agg(["sum", "count"])
    direct = df[df.group == "direct"]
    md = ["# Revision-1 checks", "",
          f"{len(df) - n_fail} of {len(df)} checks pass.", ""]
    md.append(C.md_table(summary.reset_index().rename(columns={"sum": "passed", "count": "total"})))
    md += ["",
           f"Largest |emulation - direct calculation|: "
           f"{(direct.computed - direct.expected).abs().max():.2e} (cost USD, QALY or count).",
           f"Largest |INMB difference| if the ciNPWT-arm onset timing is not held at the comparator "
           f"blend: ${cmp.difference.abs().max():.3f} per patient."]
    if n_fail:
        md += ["", "## Failures", "", C.md_table(df[~df["pass"]])]
    C.write_md("\n".join(md), "r1_checks.md")
    print("\n".join(md))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
