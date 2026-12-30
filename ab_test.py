"""Cookie Cats A/B test: design check, trust checks, analysis, simulations and a ship decision.

    python ab_test.py                 # real data (kagglehub download / cache)
    python ab_test.py --data FILE     # local cookie_cats.csv
    python ab_test.py --synthetic     # offline demo, numbers are meaningless
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from abtest import checks, data, simulate, stats as st

C, T = data.CONTROL, data.TREATMENT
INK, MUTED = "#1F2328", "#6E7781"
COL = {C: "#2F6FB3", T: "#D9822B"}      # blue / orange: distinct for common color-vision deficiencies


def charts(results: dict, sim: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#D0D7DE", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(6, 2.6), dpi=150)
    rows = [("retention_7", "7-day retention (primary)"), ("retention_1", "1-day retention (guardrail)")]
    lim = max(abs(results["retention_7"]["ci_low"]), abs(results["retention_1"]["ci_high"]), 0.005) * 100
    text_x = max(results[m]["ci_high"] for m, _ in rows) * 100 + lim * 0.25
    for i, (m, label) in enumerate(rows):
        r = results[m]
        lo, hi, d = r["ci_low"] * 100, r["ci_high"] * 100, r["diff"] * 100
        ax.plot([lo, hi], [i, i], color="#2F6FB3", lw=2.5, solid_capstyle="round")
        ax.plot(d, i, "o", color="#2F6FB3", ms=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{d:+.2f} pts  (95% CI {lo:+.2f} to {hi:+.2f}, p = {r['p_value']:.3f})", (text_x, i),
                    xytext=(0, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks([0, 1], [l for _, l in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-lim * 1.4, text_x + lim * 3.2)
    ax.set_xlabel("Treatment minus control (percentage points)")
    ax.set_title("Effect of moving the gate from level 30 to level 40", loc="left", color=INK, fontsize=10)
    ax.grid(axis="x", color="#EAEEF2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "retention_effect.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.0), dpi=150)
    looks = sorted(int(k) for k in sim["false_positive_by_looks"])
    vals = [sim["false_positive_by_looks"][k] * 100 for k in looks]
    ax.bar([str(k) for k in looks], vals, color="#2F6FB3", width=0.6)
    for k, v in zip(looks, vals):
        ax.annotate(f"{v:.1f}%", (str(k), v), xytext=(0, 3), textcoords="offset points", ha="center",
                    color=INK, fontsize=8)
    ax.axhline(5, color=MUTED, lw=1, ls="--", label="5% false positives the test promises")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_xlabel("Times the p-value was checked during the test")
    ax.set_ylabel("A/A tests called significant (%)")
    ax.set_title(f"False positives in {sim['sims']:,} simulated A/A tests with no real difference",
                 loc="left", color=INK, fontsize=10)
    ax.grid(axis="y", color="#EAEEF2", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "peeking_false_positives.png")
    plt.close(fig)


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    df = data.synthetic() if a.synthetic else data.load(a.data)
    ctrl, trt = df[df.version == C], df[df.version == T]

    out: dict = {"source": "synthetic" if a.synthetic else "Kaggle Cookie Cats (yufengsui/mobile-games-ab-testing)"}
    out["srm"] = checks.srm([len(ctrl), len(trt)])
    out["quality"] = checks.data_quality(df)

    for m in ("retention_1", "retention_7"):
        r = st.two_proportion(int(ctrl[m].sum()), len(ctrl), int(trt[m].sum()), len(trt))
        r.update(n_control=len(ctrl), n_treatment=len(trt))
        b = st.bootstrap_diff(ctrl[m].to_numpy(), trt[m].to_numpy())
        r["bootstrap_ci"] = [b["ci_low"], b["ci_high"]]
        r["bootstrap_share_below_zero"] = b["share_below_zero"]
        out[m] = r
    out["rounds"] = st.skewed_metric(ctrl.sum_gamerounds.to_numpy(), trt.sum_gamerounds.to_numpy())

    base7 = out["retention_7"]["control_rate"]
    n = min(len(ctrl), len(trt))
    out["design"] = {"primary_metric": "retention_7", "guardrail": "retention_1",
                     "mde_detectable_with_this_n": st.mde_at(n, base7),
                     "power_for_observed_gap": st.power_at(n, base7, out["retention_7"]["diff"]),
                     "users_per_group_for_0.5pt": st.sample_size(base7, -0.005),
                     "users_per_group_for_1pt": st.sample_size(base7, -0.01)}

    sim = simulate.aa_and_peeking(p=round(base7, 3))
    out["simulations"] = {"peeking": sim,
                          "power": simulate.power_check(round(base7, 3), -0.01),
                          "cuped": simulate.cuped()}

    r7, r1 = out["retention_7"], out["retention_1"]
    if out["srm"]["mismatch"]:
        decision = "Do not read results: the groups are not the intended 50/50 split."
    elif r7["ci_high"] < 0:
        decision = "Keep the gate at level 30: moving it to level 40 lowered 7-day retention."
    elif r7["ci_low"] > 0 and r1["ci_low"] > -0.005:
        decision = "Move the gate to level 40: 7-day retention rose and 1-day retention held."
    else:
        decision = "No clear winner: keep level 30 (the default) or run longer."
    out["decision"] = decision

    Path("outputs").mkdir(exist_ok=True)
    img = Path("docs/ab_test")
    img.mkdir(parents=True, exist_ok=True)
    charts(out, sim, img)
    Path("outputs/ab_test_results.json").write_text(json.dumps(out, indent=2, default=float))

    pct = lambda v: f"{v * 100:+.2f} pts"
    print("\n===== A/B TEST RESULTS (paste this block back) =====")
    q, s = out["quality"], out["srm"]
    print(f"Players: {q['rows']:,} | control {s['counts'][0]:,} ({s['share'][0]:.1%}) | treatment {s['counts'][1]:,} "
          f"({s['share'][1]:.1%}) | SRM chi-square p = {s['p_value']:.3f}")
    print(f"Duplicates {q['duplicate_users']} | missing {q['missing_values']} | zero-round players "
          f"{q['zero_round_players']:,} | max rounds {q['rounds_max']:,} (99.9th pct {q['rounds_p99_9']:.0f}) | "
          f"extreme outliers {q['extreme_outliers']}")
    for m, label in (("retention_1", "1-day retention (guardrail)"), ("retention_7", "7-day retention (primary)")):
        r = out[m]
        print(f"{label:28s} control {r['control_rate']:.2%} | treatment {r['treatment_rate']:.2%} | gap {pct(r['diff'])} "
              f"({r['relative_lift']:+.1%}) | 95% CI {pct(r['ci_low'])} to {pct(r['ci_high'])} | p = {r['p_value']:.4f} | "
              f"bootstrap: {r['bootstrap_share_below_zero']:.1%} of draws below 0")
    rr = out["rounds"]
    print(f"Rounds played: median {rr['control_median']:.0f} vs {rr['treatment_median']:.0f} | mean "
          f"{rr['control_mean']:.1f} vs {rr['treatment_mean']:.1f} | Mann-Whitney p = {rr['mann_whitney_p']:.3f}")
    d = out["design"]
    print(f"Design: smallest detectable 7-day change with {n:,}/group = {d['mde_detectable_with_this_n'] * 100:.2f} pts | "
          f"power for the observed gap = {d['power_for_observed_gap']:.0%} | users/group needed for 0.5 pt = "
          f"{d['users_per_group_for_0.5pt']:,}, for 1 pt = {d['users_per_group_for_1pt']:,}")
    p = sim
    print(f"Simulated A/A tests ({p['sims']:,}): false positives {p['false_positive_fixed']:.1%} at a fixed end vs "
          f"{p['false_positive_peeking']:.1%} when checking {p['looks']} times")
    pw = out["simulations"]["power"]
    print(f"Power check: formula says {pw['n_per_group']:,}/group for 80% power -> simulated power {pw['simulated_power']:.1%}")
    cu = out["simulations"]["cuped"]
    print(f"CUPED (rho {cu['rho']}): variance cut {cu['variance_reduction']:.1%} (theory {cu['theory_reduction']:.0%}), "
          f"power {cu['power_raw']:.0%} -> {cu['power_cuped']:.0%}")
    print(f"DECISION: {decision}")
    return out


if __name__ == "__main__":
    main()
