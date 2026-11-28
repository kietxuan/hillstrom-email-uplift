"""Held-out ranking evaluation with paired, arm-stratified bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .data_analysis import CAMPAIGNS, CONTROL
from .configuration import validate_analysis_plan
from .metrics import (difference_interval, percentile_interval, qini_curve,
                      qini_score, top_fraction_effect)


def evaluate_ranking(predictions, plan, log=print):
    validate_analysis_plan(plan)
    metric_rows, delta_rows, top_rows, curve_rows, boot_rows, tier_rows = [], [], [], [], [], []
    reps = plan["bootstrap_repetitions"]
    for number, (campaign, key) in enumerate(zip(CAMPAIGNS, ["mens", "womens"])):
        log(f"Held-out evaluation: {campaign}; {reps} paired stratified bootstrap samples")
        pair = predictions[predictions.segment.isin([campaign, CONTROL])].reset_index(drop=True)
        y, t = pair.visit.to_numpy(), pair.segment.eq(campaign).to_numpy().astype(int)
        scores = {"T-Learner": pair[f"uplift_{key}"].to_numpy(),
                  "History rule": pair[plan["history_rule"][campaign]].to_numpy(dtype=float),
                  "Random targeting": np.zeros(len(pair))}
        methods = list(scores)
        points = {method: qini_score(y, score, t) for method, score in scores.items()}
        draws = {method: np.empty(reps) for method in methods}
        top_draws = {(method, fraction): np.empty(reps)
                     for method in methods for fraction in plan["top_fractions"]}
        grid = np.linspace(0, 1, 101)
        curve_draws = np.empty((reps, len(grid)))
        rng = np.random.default_rng(plan["seed"] + 200 + number)
        ti, ci = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
        for b in range(reps):
            idx = np.r_[rng.choice(ti, len(ti), replace=True), rng.choice(ci, len(ci), replace=True)]
            by, bt = y[idx], t[idx]
            for method, score in scores.items():
                bs = score[idx]
                draws[method][b] = 0.0 if method == "Random targeting" else qini_score(by, bs, bt)
                for fraction in plan["top_fractions"]:
                    top_draws[method, fraction][b] = top_fraction_effect(by, bs, bt, fraction)[0]
            bx, bg = qini_curve(by, scores["T-Learner"][idx], bt)
            curve_draws[b] = np.interp(grid, bx / len(idx), bg)
        lo_band, hi_band = np.quantile(curve_draws, [0.025, 0.975], axis=0)
        for method, score in scores.items():
            lo, hi = percentile_interval(draws[method])
            metric_rows.append({"campaign": campaign, "method": method, "n_pair": len(pair),
                "normalized_qini": points[method], "ci_low": lo, "ci_high": hi,
                "bootstrap_repetitions": reps,
                "uncertainty": "95% percentile; paired arm-stratified; fitted model fixed"})
            cx, cg = qini_curve(y, score, t)
            for fraction, gain in zip(grid, np.interp(grid, cx / len(pair), cg)):
                i = int(round(fraction * 100))
                curve_rows.append({"campaign": campaign, "method": method,
                    "fraction_of_pair_sample": fraction, "adjusted_incremental_visits": gain,
                    "pointwise_ci_low": lo_band[i] if method == "T-Learner" else np.nan,
                    "pointwise_ci_high": hi_band[i] if method == "T-Learner" else np.nan})
            for fraction in plan["top_fractions"]:
                estimate, nt, nc = top_fraction_effect(y, score, t, fraction)
                lo, hi = percentile_interval(top_draws[method, fraction])
                top_rows.append({"campaign": campaign, "method": method, "fraction": fraction,
                    "observed_uplift": estimate, "ci_low": lo, "ci_high": hi,
                    "effective_n_treatment": nt, "effective_n_control": nc,
                    "tie_policy": "fractional inclusion within cutoff ties",
                    "ci_method": "arm-stratified bootstrap; selection recomputed; fixed fitted model"})
        for comparator in ["History rule", "Random targeting"]:
            delta = draws["T-Learner"] - draws[comparator]
            lo, hi = percentile_interval(delta)
            delta_rows.append({"campaign": campaign, "contrast": f"T-Learner minus {comparator}",
                "qini_difference": points["T-Learner"] - points[comparator], "ci_low": lo,
                "ci_high": hi, "positive_difference_supported_95pct": bool(lo > 0),
                "interpretation": "pointwise exploratory CI; no multiplicity correction"})
        for b in range(reps):
            boot_rows.append({"campaign": campaign, "replicate": b,
                "qini_tlearner": draws["T-Learner"][b], "qini_history": draws["History rule"][b],
                "delta_vs_history": draws["T-Learner"][b] - draws["History rule"][b]})
        # Tertile cutoffs depend on held-out covariates/scores only, not outcomes.
        q1, q2 = np.quantile(scores["T-Learner"], [1 / 3, 2 / 3])
        labels = np.where(scores["T-Learner"] <= q1, "Low",
                          np.where(scores["T-Learner"] <= q2, "Medium", "High"))
        for label in ["Low", "Medium", "High"]:
            mask = labels == label
            yt, yc = y[mask & (t == 1)], y[mask & (t == 0)]
            effect, lo, hi = difference_interval(yt, yc)
            tier_rows.append({"campaign": campaign, "tier": label, "n_treatment": len(yt),
                "n_control": len(yc), "observed_uplift": effect, "ci_low": lo, "ci_high": hi,
                "mean_predicted_uplift": float(scores["T-Learner"][mask].mean()) if mask.any() else np.nan,
                "lower_score_tertile": q1, "upper_score_tertile": q2,
                "definition": "score-only test tertiles, no outcome-dependent cutoffs; ties kept together"})
    return {"qini_metrics": pd.DataFrame(metric_rows), "qini_paired_differences": pd.DataFrame(delta_rows),
            "top_fraction_uplift": pd.DataFrame(top_rows), "qini_curves": pd.DataFrame(curve_rows),
            "qini_bootstrap_draws": pd.DataFrame(boot_rows), "score_tier_uplift": pd.DataFrame(tier_rows)}
