"""
r1_common.py -- shared helpers for the revision-1 analyses (r1_*.py).

Reads the engine (inputs.py / model.py) READ-ONLY. Nothing here changes base-case
behaviour; every revision scenario is expressed as `sample` overrides or run kwargs.

DEPTH-SPECIFIC EFFECT. The engine applies one relative risk to total onset risk and then
splits onsets by a constant deep fraction. Depth-specific effects (RR_sup, RR_deep) are
reproduced exactly by running the ciNPWT arm only with
    RR_eff       = f_sup * RR_sup + f_deep * RR_deep
    frac_deep_B  = f_deep * RR_deep / RR_eff,   frac_sup_B = 1 - frac_deep_B
    onset weight = the comparator arm's blended weight, for both depths
so that, in every onset cycle, ciNPWT-arm deep onsets are RR_deep x comparator deep onsets
and superficial onsets are RR_sup x comparator superficial onsets. The weight override is
needed because the blended onset timing depends on the deep fraction; without it the
change of infection mix would also move arm-B onset timing slightly.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import inputs as I
import model

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "results"))

STRATA = dict(I.SETTINGS["strata"])
STRATUM_ORDER = ("low", "intermediate", "high")
WTP = float(I.SETTINGS["wtp_primary"])
WTPS = (0.0, 50_000.0, 100_000.0, 150_000.0)

#: Verified from the Cochrane full text (Norman 2022, CD009261.pub7, PMCID PMC9040710,
#: section "Types of SSI"; Analysis 1.4 and 1.5). Exploratory analysis in that review.
COCHRANE_SUP = {"rr": 0.70, "lo": 0.53, "hi": 0.92, "studies": 22, "n": 5539, "i2": 70}
COCHRANE_DEEP = {"rr": 0.95, "lo": 0.76, "hi": 1.18, "studies": 22, "n": 8521, "i2": 0}

#: (key, RR superficial, RR deep, label)
DEPTH_SCENARIOS = (
    ("depth_061_061", 0.61, 0.61, "Equal effect, base case"),
    ("depth_059_066", 0.59, 0.66, "Superficial 0.59, deep 0.66 (Patel, single source)"),
    ("depth_070_066", 0.70, 0.66, "Superficial 0.70, deep 0.66 (mixed sources)"),
    ("depth_070_095", 0.70, 0.95, "Superficial 0.70, deep 0.95 (Cochrane)"),
    ("depth_061_095", 0.61, 0.95, "Superficial 0.61, deep 0.95 (mixed sources, hypothetical pair)"),
    ("depth_070_100", 0.70, 1.00, "Superficial 0.70, no deep effect (assumed null, hypothetical pair)"),
    ("depth_061_100", 0.61, 1.00, "Superficial 0.61, no deep effect"),
)

_W_DEEP = ("w_onset_deep_m1", "w_onset_deep_m2", "w_onset_deep_m3")
_W_SUP = ("w_onset_sup_m1", "w_onset_sup_m2", "w_onset_sup_m3")


def _get(name, sample):
    return model.val(I.param_by_name(name), sample)


def mix(sample=None):
    """(deep fraction, superficial fraction), normalized as the engine does."""
    d, s = _get("frac_deep", sample), _get("frac_sup", sample)
    return d / (d + s), s / (d + s)


def blended_weights(sample=None):
    fd, fs = mix(sample)
    return [fd * _get(d, sample) + fs * _get(s, sample) for d, s in zip(_W_DEEP, _W_SUP)]


def depth_arm_b(rr_sup, rr_deep, sample=None, exact_timing=True):
    """(RR_eff, sample for the ciNPWT arm)."""
    fd, fs = mix(sample)
    rr_eff = fs * rr_sup + fd * rr_deep
    fd_b = fd * rr_deep / rr_eff
    out = dict(sample or {})
    out["frac_deep"] = fd_b
    out["frac_sup"] = 1.0 - fd_b
    if exact_timing:
        for k, w in enumerate(blended_weights(sample)):
            out[_W_DEEP[k]] = w
            out[_W_SUP[k]] = w
    return rr_eff, out


def depth_pair(p, rr_sup, rr_deep, sample=None, exact_timing=True, **kw):
    rr_eff, sb = depth_arm_b(rr_sup, rr_deep, sample, exact_timing)
    a = model.run_arm("A_standard", p_base=p, sample=sample, **kw)
    b = model.run_arm("B_cinpwt", p_base=p, sample=sb, rr=rr_eff, **kw)
    return a, b


def depth_inc(p, rr_sup, rr_deep, wtp=WTP, **kw):
    a, b = depth_pair(p, rr_sup, rr_deep, **kw)
    return a, b, model.incremental(b, a, wtp=wtp)


def solve(f, lo, hi):
    """Root of f on [lo, hi]; NaN if no sign change."""
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return float("nan")
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=300))


def objective(inc_dict, wtp):
    """INMB at wtp; wtp = 0 is the cost-neutral criterion (minus incremental cost)."""
    return wtp * inc_dict["inc_qaly"] - inc_dict["inc_cost"]


def write_csv(df: pd.DataFrame, name: str) -> str:
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", newline="") as fh:
        fh.write("# " + I.RESULTS_BANNER.replace("\n", " ") + "\n")
        df.to_csv(fh, index=False)
    print(f"  wrote results/{name}  ({len(df)} rows)")
    return path


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(RESULTS_DIR, name), skiprows=1)


def write_md(text: str, name: str) -> None:
    with open(os.path.join(RESULTS_DIR, name), "w") as fh:
        fh.write(text.rstrip() + "\n")
    print(f"  wrote results/{name}")


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


# --------------------------------------------------------------------------- #
# Direct cohort calculation, independent of model.py (inputs.py values only)   #
# --------------------------------------------------------------------------- #
def direct_depth(p, rr_sup, rr_deep, horizon=24, disc=0.03, device=None, age0=None):
    """Closed cohort bookkeeping with no transition matrix: ciNPWT-arm onsets of each depth
    in each cycle equal RR_depth x comparator onsets of that depth. Returns
    (incremental cost, incremental QALY, per-arm dict)."""
    v = lambda n: float(I.param_by_name(n).value)
    c = lambda n: float(I.cost_2025(I.param_by_name(n)))
    T = int(horizon)
    age = v("age_start") if age0 is None else float(age0)
    sex = v("frac_male")
    alive = np.ones(T + 1)
    for t in range(T):
        q = I.background_mortality(age + t / 12.0, sex, t=1.0 / 12.0)
        if t == 0:
            q = 1.0 - (1.0 - q) * (1.0 - v("p_periop_death"))
        alive[t + 1] = alive[t] * (1.0 - q)
    fd = v("frac_deep") / (v("frac_deep") + v("frac_sup"))
    fs = 1.0 - fd
    w = [fd * v(d) + fs * v(s) for d, s in zip(_W_DEEP, _W_SUP)]
    m = v("m_ssi_cost")
    types = {
        "deep": (fd, [m * c(f"c_ssi_deep_{t}") for t in ("0_6mo", "6_12mo", "12_24mo")],
                 v("du_deep"), 12),
        "sup": (fs, [m * c(f"c_ssi_sup_{t}") for t in ("0_6mo", "6_12mo", "12_24mo")],
                v("du_sup"), 3),
    }
    hc = np.ones(T + 1)
    hc[0] = hc[-1] = 0.5
    years = np.arange(T + 1) / 12.0
    df = (1.0 + disc) ** (-years)
    dev = c("c_device_cinpwt") if device is None else float(device)
    arms = {}
    for arm, rr in (("A", {"deep": 1.0, "sup": 1.0}), ("B", {"deep": rr_deep, "sup": rr_sup})):
        cost = dev if arm == "B" else c("c_dressing_standard")
        utility = v("u_well") * alive
        for key, (frac, tolls, du, width) in types.items():
            for k in range(3):
                onset = k + 1
                if onset > T:
                    continue
                n = alive[onset] * p * frac * w[k] * rr[key]
                for off, toll in zip((0, 6, 12), tolls):
                    if onset + off <= T:
                        cost += n * toll * df[onset + off]
                for t in range(onset, min(onset + width, T + 1)):
                    utility[t] -= n * du * alive[t] / alive[onset]
        arms[arm] = {"cost": float(cost), "qaly": float(np.sum(utility * hc * df) / 12.0)}
    return (arms["B"]["cost"] - arms["A"]["cost"],
            arms["B"]["qaly"] - arms["A"]["qaly"], arms)
