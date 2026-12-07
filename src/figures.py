"""Static scientific figures, exported as PNG and vector PDF."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from .data_analysis import ARMS, CAMPAIGNS, CONTROL, GROUPS, SHORT

COLORS = {CONTROL: "#727B86", CAMPAIGNS[0]: "#0072B2", CAMPAIGNS[1]: "#8A4FA0"}
METHOD_COLORS = {"T-Learner": "#0072B2", "History rule": "#D17B0F", "Random targeting": "#727B86"}


def configure_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
        "axes.axisbelow": True, "legend.frameon": False})


def errors(frame, estimate, scale=1):
    center = frame[estimate].to_numpy() * scale
    return np.maximum(0, np.vstack([center - frame.ci_low.to_numpy() * scale,
                                    frame.ci_high.to_numpy() * scale - center]))


def make_figures(df, predictions, tables, output):
    configure_style()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = []

    def save(fig, stem, rq, title, caption):
        main_names = {
            "fig00_methodology": ("fig01_methodology", 1),
            "fig01b_covariate_balance": ("fig02_covariate_balance", 2),
            "visit_only_effects": ("fig03_visit_effects", 3),
            "fig03_predicted_uplift": ("fig04_predicted_uplift", 4),
            "fig07_score_tier_uplift": ("fig05_score_tiers", 5),
            "fig06_qini_curves": ("fig06_qini_curves", 6),
            "fig08_outcome_calibration": ("fig07_outcome_calibration", 7),
            "fig05_subgroup_effects": ("fig08_purchase_history", 8),
            "fig04_subgroup_heatmaps": ("fig09_purchase_history_heatmap", 9)}
        extra_names = {"fig02_campaign_performance": ("figS01_campaign_outcomes", 1),
                       "fig02b_average_treatment_effects": ("figS02_average_outcome_effects", 2),
                       "fig09_top_fraction_uplift": ("figS03_top_fraction_effects", 3)}
        role = "main" if stem in main_names else "supplementary"
        stem, order = (main_names if role == "main" else extra_names)[stem]
        directory = output / role
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{stem}.png", dpi=220, bbox_inches="tight")
        for extension in ["pdf"]:
            fig.savefig(directory / f"{stem}.{extension}", bbox_inches="tight")
        plt.close(fig)
        catalog.append({"figure": stem, "research_question": rq, "title": title,
            "analysis_role": role, "figure_order": order, "caption": caption,
            "png": f"results/figures/{role}/{stem}.png", "pdf": f"results/figures/{role}/{stem}.pdf"})

    # Train and inference are drawn separately to avoid implying one-model inference.
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set(xlim=(0, 12), ylim=(0, 7)); ax.axis("off")
    def box(x, y, w, h, text, color="#EFF3F7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                   facecolor=color, edgecolor="#B7C2CC", linewidth=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#526270"})
    ax.text(0, 6.85, "Training: learn each outcome model from its own randomized arm", weight="bold")
    box(0.15, 5.45, 2.3, 0.85, "Pre-campaign features\n+ observed visit")
    box(3.1, 5.45, 2.6, 0.85, "60% train / 20% validation\nSelect settings on validation")
    arrow((2.55, 5.87), (3.0, 5.87))
    for i, (arm, label) in enumerate(zip(ARMS, ["Control RF", "Men's RF", "Women's RF"])):
        y = 6.0 - i * 1.05
        box(6.45, y - 0.35, 2.1, 0.7, f"{SHORT[arm]} rows", "#F4F6F8")
        box(9.25, y - 0.35, 2.1, 0.7, label)
        arrow((5.8, 5.87), (6.35, y)); arrow((8.65, y), (9.15, y))
    ax.text(0, 3.25, "Inference: the same customer's features go through all three fitted models", weight="bold")
    box(0.15, 1.45, 2.3, 1.0, "Same customer X\nNo outcomes required")
    box(3.3, 1.0, 2.7, 1.9, "p(control)\np(Men's)\np(Women's)")
    box(6.85, 1.0, 2.25, 1.9, "Men's uplift\n= p(Men's) - p(control)\n\nWomen's uplift\n= p(Women's) - p(control)")
    box(9.7, 1.35, 2.0, 1.2, "Rank customers\nEvaluate on 20% test")
    arrow((2.55, 1.95), (3.2, 1.95)); arrow((6.1, 1.95), (6.75, 1.95)); arrow((9.2, 1.95), (9.6, 1.95))
    ax.text(0, 0.25, "After selection, refit on train + validation (80%). Test outcomes never select model settings.", fontsize=10)
    save(fig, "fig00_methodology", "Method", "From randomized arms to uplift rankings",
         "Three Random Forest outcome models share a feature encoder. Hyperparameters are selected using validation Qini; final models use 80% development data. The same held-out X is scored under every arm.")

    balance = tables["covariate_balance"]
    features = balance.feature.unique()
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    for offset, campaign in zip([-0.12, 0.12], CAMPAIGNS):
        part = balance[balance.campaign == campaign].set_index("feature").loc[features]
        ax.scatter(part.absolute_smd, np.arange(len(features)) + offset, color=COLORS[campaign], label=SHORT[campaign], s=36)
    ax.axvline(0.1, color="#9EA5AD", ls="--", label="0.10 reference")
    ax.set(yticks=np.arange(len(features)), yticklabels=features,
           xlabel="Absolute standardized mean difference versus control", title="Pre-campaign covariates are closely balanced")
    ax.invert_yaxis(); ax.legend(loc="lower right")
    save(fig, "fig01b_covariate_balance", "RQ1", "Pre-campaign covariate balance",
         "Continuous and binary features use pooled standard deviations; categorical levels are indicator variables. The 0.10 line is a descriptive heuristic, not a randomization test.")

    summary = tables["campaign_summary"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0))
    for ax, outcome, label in zip(axes, ["visit", "conversion", "spend"],
                                  ["Visit rate (%)", "Conversion rate (%)", "Spend per customer (USD)"]):
        part = summary[summary.outcome == outcome].set_index("arm").loc[ARMS]
        scale = 1 if outcome == "spend" else 100
        ax.bar(range(3), part["mean"] * scale, color=[COLORS[a] for a in ARMS], width=0.6,
               yerr=errors(part, "mean", scale), capsize=4)
        ax.set(xticks=range(3), xticklabels=[SHORT[a].replace(" Email", "\nEmail") for a in ARMS], ylabel=label)
        ax.set_ylim(bottom=0)
    fig.suptitle("Email groups show higher visits, conversions and average spend", y=1.02)
    fig.tight_layout()
    save(fig, "fig02_campaign_performance", "RQ1", "Observed outcomes by randomized arm",
         "Full dataset. Error bars: 95% Wilson intervals for binary outcomes and 2,000-replicate within-arm percentile bootstrap intervals for mean spend. Spend includes customers with zero spending.")

    effects = tables["average_effects"]
    # RQ1 compares visit rates and effects in a single figure.
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    visits = summary[summary.outcome == "visit"].set_index("arm").loc[ARMS]
    bars = axes[0].bar(range(3), visits["mean"] * 100, width=0.58,
        color=[COLORS[a] for a in ARMS], yerr=errors(visits, "mean", 100), capsize=4)
    axes[0].bar_label(bars, labels=[f"{v*100:.2f}%" for v in visits["mean"]], padding=10, fontsize=10)
    axes[0].set(xticks=range(3), xticklabels=[SHORT[a].replace(" Email", "\nEmail") for a in ARMS],
                ylabel="Website visit rate (%)", ylim=(0, 22), title="Observed website visits")
    visit_effects = effects[effects.outcome == "visit"].set_index("campaign").loc[CAMPAIGNS]
    for i, campaign in enumerate(CAMPAIGNS):
        row = visit_effects.loc[[campaign]]
        axes[1].errorbar(row.effect * 100, [i], xerr=errors(row, "effect", 100),
                        fmt="o", capsize=5, color=COLORS[campaign], ms=7)
        axes[1].text(10.1, i, f"+{row.effect.iloc[0]*100:.2f} pp", ha="right", va="center", color=COLORS[campaign])
    axes[1].axvline(0, color="#939DA6", ls="--")
    axes[1].set(yticks=[0, 1], yticklabels=[SHORT[a] for a in CAMPAIGNS],
                xlabel="Effect versus No Email (percentage points)", xlim=(-0.5, 10.5),
                ylim=(1.5, -0.5), title="Average visit effects, 95% CI")
    fig.tight_layout(w_pad=2.5)
    save(fig, "visit_only_effects", "RQ1", "Both email campaigns increase average website visits",
         "Full dataset, n=64,000. Left: observed visit rates with Wilson 95% intervals. Right: campaign-minus-control differences with pointwise Newcombe-Wilson 95% intervals. pp means percentage points. The right panel is not a direct comparison between the two campaigns.")

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7))
    for ax, outcome, label in zip(axes, ["visit", "conversion", "spend"],
                                  ["Visit effect (percentage points)", "Conversion effect (percentage points)", "Spend effect (USD/customer)"]):
        part = effects[effects.outcome == outcome].set_index("campaign").loc[CAMPAIGNS]
        scale = 1 if outcome == "spend" else 100
        for i, campaign in enumerate(CAMPAIGNS):
            row = part.loc[[campaign]]
            ax.errorbar(row.effect * scale, [i], xerr=errors(row, "effect", scale), fmt="o", capsize=4, color=COLORS[campaign])
        ax.axvline(0, color="#969FA8", ls="--")
        ax.set(yticks=[0, 1], yticklabels=[SHORT[a] for a in CAMPAIGNS], xlabel=label, ylim=(-0.5, 1.5))
        ax.invert_yaxis()
    fig.tight_layout()
    save(fig, "fig02b_average_treatment_effects", "RQ1", "Average effects versus No Email",
         "Differences in full-data means versus the same control arm. Binary-outcome bars are pointwise 95% Newcombe-Wilson intervals; spend uses arm-stratified bootstrap. These are not direct Men's-versus-Women's contrasts.")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), sharex=True, sharey=True)
    pooled = np.r_[predictions.uplift_mens, predictions.uplift_womens] * 100
    bins = np.linspace(pooled.min(), pooled.max(), 35)
    for ax, campaign, key in zip(axes, CAMPAIGNS, ["mens", "womens"]):
        ax.hist(predictions[f"uplift_{key}"] * 100, bins=bins, color=COLORS[campaign], alpha=0.85)
        ax.axvline(0, color="#576675", ls="--")
        ax.set(title=SHORT[campaign], xlabel="Predicted uplift (percentage points)")
    axes[0].set_ylabel("Test customers")
    fig.tight_layout()
    save(fig, "fig03_predicted_uplift", "RQ2", "Distribution of predicted visit uplift",
         "All 12,800 test rows scored under all three arms. Spread and negative predictions describe the fitted models; they do not establish true individual treatment effects.")

    sub = tables["subgroup_uplift"]
    predicted = sub.pivot(index="purchase_group", columns="campaign", values="mean_predicted_uplift").reindex(index=GROUPS, columns=CAMPAIGNS) * 100
    observed = sub.pivot(index="purchase_group", columns="campaign", values="observed_uplift").reindex(index=GROUPS, columns=CAMPAIGNS) * 100
    bound = np.nanmax(np.abs(np.r_[predicted.to_numpy().ravel(), observed.to_numpy().ravel()]))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), layout="constrained")
    for ax, matrix, title in zip(axes, [predicted, observed], ["Predicted mean uplift", "Observed uplift"]):
        im = ax.imshow(matrix, cmap="PuOr", vmin=-bound, vmax=bound, aspect="auto")
        for i in range(3):
            for j in range(2):
                value = matrix.iloc[i, j]
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if abs(value) > 0.65 * bound else "#18212B", weight="bold")
        ax.set(xticks=[0, 1], xticklabels=["Men's Email", "Women's Email"], yticks=range(3), yticklabels=GROUPS, title=title)
    fig.colorbar(im, ax=axes, label="Visit uplift (percentage points)", shrink=0.85)
    save(fig, "fig04_subgroup_heatmaps", "RQ3", "Predicted and observed effects by purchase history",
         "Matched treatment-control test samples in each campaign. Both panels share a diverging scale centered at zero. Heatmap colors show point estimates; uncertainty appears in the main purchase-history figure.")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharex=True)
    for ax, campaign in zip(axes, CAMPAIGNS):
        part = sub[sub.campaign == campaign].set_index("purchase_group").loc[GROUPS]
        ax.errorbar(part.observed_uplift * 100, np.arange(3), xerr=errors(part, "observed_uplift", 100), fmt="o", capsize=4, color=COLORS[campaign], label="Observed, 95% CI")
        ax.scatter(part.mean_predicted_uplift * 100, np.arange(3) + 0.16, marker="D", facecolors="none", edgecolors="#263747", label="Predicted mean")
        labels = GROUPS
        ax.set(yticks=range(3), yticklabels=labels, title=SHORT[campaign], xlabel="Visit uplift (percentage points)", ylim=(-0.5, 2.6))
        ax.invert_yaxis(); ax.axvline(0, color="#9BA4AC", ls="--"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig05_subgroup_effects", "RQ3", "Observed subgroup effects with uncertainty",
         "Held-out test only; 95% Newcombe-Wilson intervals. Hollow diamonds are means of model scores and have no individual-effect ground truth. Between-group contrasts are evaluated separately, with Holm adjustment over six exploratory comparisons.")

    curves = tables["qini_curves"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for ax, campaign in zip(axes, CAMPAIGNS):
        for method in ["T-Learner", "History rule", "Random targeting"]:
            part = curves[(curves.campaign == campaign) & (curves.method == method)]
            color = COLORS[campaign] if method == "T-Learner" else METHOD_COLORS[method]
            ax.plot(part.fraction_of_pair_sample * 100, part.adjusted_incremental_visits, color=color,
                    ls="--" if method == "Random targeting" else "-", label=method, lw=2)
            if method == "T-Learner":
                ax.fill_between(part.fraction_of_pair_sample * 100, part.pointwise_ci_low, part.pointwise_ci_high, color=color, alpha=0.13)
        ax.set(title=SHORT[campaign], xlabel="Ranked treatment-control test sample selected (%)", ylabel="Control-adjusted incremental visits", xlim=(0, 100))
        ax.axhline(0, color="#CAD0D6", lw=0.8); ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig06_qini_curves", "Supplementary", "Held-out Qini curves versus two baselines",
         "Qini gain is R_t(k) - R_c(k) N_t(k)/N_c(k); it is not total incremental visits if all selected customers were treated. Score ties are evaluated as whole blocks. Random is the expected diagonal. Shading is a pointwise 95% arm-stratified bootstrap band conditional on the fitted model, not a simultaneous confidence band.")

    tiers = tables["score_tier_uplift"]
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.0), sharey=True)
    for ax, campaign in zip(axes, CAMPAIGNS):
        part = tiers[tiers.campaign == campaign].set_index("tier").loc[["Low", "Medium", "High"]]
        ax.errorbar(range(3), part.observed_uplift * 100, yerr=errors(part, "observed_uplift", 100), color=COLORS[campaign], fmt="o-", capsize=4, label="Observed, 95% CI")
        ax.plot(range(3), part.mean_predicted_uplift * 100, "D--", color="#414F5B", ms=5, label="Predicted mean")
        ax.set(xticks=range(3), xticklabels=["Low", "Medium", "High"], xlabel="Predicted-uplift group", title=SHORT[campaign])
        ax.axhline(0, color="#A6AFB7", ls="--"); ax.legend(fontsize=8)
    axes[0].set_ylabel("Visit uplift (percentage points)"); fig.tight_layout()
    save(fig, "fig07_score_tier_uplift", "RQ2", "Observed effects across predicted-uplift thirds",
         "Held-out treatment-control pairs. Test score tertiles use no outcomes; ties remain together. Observed effects use pointwise Newcombe-Wilson 95% intervals. The rising point estimates provide a descriptive check of ranking; this plot alone does not test every tier contrast or prove superiority over a targeting baseline. Qini comparisons are supplementary.")

    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.7), sharex=True, sharey=True)
    for ax, arm, key in zip(axes, ARMS, ["control", "mens", "womens"]):
        part = predictions[predictions.segment == arm]
        freq, pred = calibration_curve(part.visit, part[f"p_{key}"], n_bins=6, strategy="quantile")
        ax.plot([0, 0.5], [0, 0.5], "--", color="#969FA8")
        ax.plot(pred, freq, "o-", color=COLORS[arm])
        ax.set(title=SHORT[arm], xlabel="Mean predicted visit probability", xlim=(0, 0.5), ylim=(0, 0.5))
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(1)); ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    axes[0].set_ylabel("Observed visit frequency"); fig.tight_layout()
    save(fig, "fig08_outcome_calibration", "Diagnostic", "Calibration of the three outcome models",
         "Held-out rows in their assigned arm; six quantile bins per model. This diagnoses outcome probability predictions, not individual causal-effect accuracy. No model settings are changed after this check.")

    top = tables["top_fraction_uplift"]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.1), sharey=True)
    for ax, campaign in zip(axes, CAMPAIGNS):
        for method, offset in zip(["T-Learner", "History rule", "Random targeting"], [-0.8, 0, 0.8]):
            part = top[(top.campaign == campaign) & (top.method == method)]
            color = COLORS[campaign] if method == "T-Learner" else METHOD_COLORS[method]
            ax.errorbar(part.fraction * 100 + offset, part.observed_uplift * 100,
                yerr=errors(part, "observed_uplift", 100), fmt="o-", capsize=3, color=color, label=method, ms=4)
        ax.axhline(0, color="#B4BCC3", ls="--")
        ax.set(title=SHORT[campaign], xlabel="Fraction selected (%)", xticks=[10, 30, 50, 100]); ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed selected-group uplift (percentage points)"); fig.tight_layout()
    save(fig, "fig09_top_fraction_uplift", "Supplementary", "Effects in predeclared targeting fractions",
         "Top 10%, 30%, 50%, and 100%; fractional weights resolve cutoff ties without outcome-based selection. Bars are 95% percentile arm-stratified bootstrap intervals with selection recomputed. Horizontal offsets improve readability. Random denotes expected uniform inclusion.")
    return pd.DataFrame(catalog).sort_values(["analysis_role", "figure_order", "figure"], kind="stable").reset_index(drop=True)
