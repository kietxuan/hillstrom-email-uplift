"""Data audit, experiment summaries and independently observed effects."""
from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import train_test_split

from .configuration import validate_analysis_plan
from .metrics import (bootstrap_means, difference_interval, holm_adjust,
                      percentile_interval, wilson_interval)

CONTROL = "No E-Mail"
CAMPAIGNS = ["Mens E-Mail", "Womens E-Mail"]
ARMS = [CONTROL, *CAMPAIGNS]
SHORT = {CONTROL: "No Email", CAMPAIGNS[0]: "Men's Email", CAMPAIGNS[1]: "Women's Email"}
SOURCE_NAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
SOURCE_RELATIVE = "data/raw/" + SOURCE_NAME
GROUPS = ["Men only", "Women only", "Both"]


def purchase_groups(df):
    return pd.Series(np.select(
        [(df.mens == 1) & (df.womens == 0), (df.mens == 0) & (df.womens == 1),
         (df.mens == 1) & (df.womens == 1)],
        ["Men only", "Women only", "Both"], default="Neither"), index=df.index)


def load_data(root, plan):
    validate_analysis_plan(plan)
    path = root / SOURCE_RELATIVE
    df = pd.read_csv(path)
    expected = ["recency", "history_segment", "history", "mens", "womens", "zip_code",
                "newbie", "channel", "segment", "visit", "conversion", "spend"]
    if df.columns.tolist() != expected:
        raise ValueError("CSV schema differs from the documented Hillstrom schema.")
    if df.isna().any().any():
        raise ValueError("Unexpected missing data: revise the documented cleaning plan first.")
    if set(df.segment.unique()) != set(ARMS):
        raise ValueError("Unexpected treatment arms.")
    for col in ["mens", "womens", "newbie", "visit", "conversion"]:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"Nonbinary values in {col}.")
    if not df.recency.between(1, 12).all() or (df[["history", "spend"]] < 0).any().any():
        raise ValueError("Unexpected range of recency/history/spend.")
    if ((df.conversion > df.visit) | ((df.spend > 0) & (df.conversion == 0))).any():
        raise ValueError("Inconsistent visit/conversion/spend outcomes.")
    # Synthetic row_id is a reproducible source position, NOT a customer identifier.
    df.insert(0, "row_id", np.arange(len(df)))
    df["purchase_group"] = purchase_groups(df)
    if set(plan["features"]) & {"segment", "visit", "conversion", "spend", "row_id"}:
        raise ValueError("Outcome, treatment or row identifier leaked into features.")
    return df


def audit_tables(df, plan):
    raw = df.drop(columns=["row_id", "purchase_group"])
    audit = pd.DataFrame({"column": raw.columns, "dtype": raw.dtypes.astype(str).values,
                          "missing": raw.isna().sum().values,
                          "unique_values": raw.nunique().values})
    counts = df.groupby("segment", observed=True).size().reindex(ARMS).rename("n").reset_index()
    subgroups = pd.crosstab(df.purchase_group, df.segment).reindex(columns=ARMS)
    numeric = raw.select_dtypes(include="number").describe().T.reset_index(names="feature")
    meanings = {
        "recency": "Months since the last purchase before the experiment",
        "history_segment": "Binned dollars spent in the previous year; redundant with history",
        "history": "Dollars spent in the previous year",
        "mens": "Purchased men's merchandise in previous year; not gender",
        "womens": "Purchased women's merchandise in previous year; not gender",
        "zip_code": "Area class Urban/Suburban/Rural; source spells Surburban",
        "newbie": "New customer within the previous twelve months",
        "channel": "Purchase channel in the previous year",
        "segment": "Randomized email assignment",
        "visit": "Visited website within the two-week follow-up",
        "conversion": "Purchased within the two-week follow-up",
        "spend": "Dollars spent within the two-week follow-up, including zero",
    }
    dictionary = pd.DataFrame([{"column": c, "definition": meanings[c],
        "role": "feature" if c in plan["features"] else
            ("treatment" if c == "segment" else "primary outcome" if c == "visit" else
             "secondary outcome" if c in ["conversion", "spend"] else "omitted derived feature")}
        for c in raw.columns])
    return {"data_dictionary": dictionary, "data_audit": audit, "group_counts": counts,
            "purchase_group_counts": subgroups.reset_index(), "numeric_summary": numeric,
            "duplicate_audit": pd.DataFrame([{
                "n_rows": len(raw), "exact_duplicate_rows_after_first": int(raw.duplicated().sum()),
                "rows_retained": len(raw), "has_customer_id": False,
                "decision": "Retain; equal attribute/outcome rows do not establish duplicate customers"}])}


def make_splits(df, plan):
    validate_analysis_plan(plan)
    train_val, test = train_test_split(df.row_id.to_numpy(), test_size=plan["test_fraction"],
                                      stratify=df.segment, random_state=plan["seed"])
    relative_val = plan["validation_fraction"] / (1 - plan["test_fraction"])
    train, val = train_test_split(train_val, test_size=relative_val,
        stratify=df.loc[train_val, "segment"], random_state=plan["seed"] + 1)
    result = {"train": df.loc[np.sort(train)].copy(),
              "validation": df.loc[np.sort(val)].copy(), "test": df.loc[np.sort(test)].copy()}
    assignment = pd.concat([frame[["row_id", "segment"]].assign(split=name)
                            for name, frame in result.items()]).sort_values("row_id")
    if assignment.row_id.nunique() != len(df) or len(assignment) != len(df):
        raise AssertionError("Split overlap or dropped rows.")
    return result, assignment


def balance_table(df, plan):
    # Categorical levels and binary indicators use Bernoulli variance.
    continuous = {c: df[c].astype(float) for c in plan["numeric_features"]}
    for c in plan["categorical_features"]:
        for level in sorted(df[c].unique()):
            continuous[f"{c}={level}"] = (df[c] == level).astype(float)
    rows = []
    for campaign in CAMPAIGNS:
        for feature, values in continuous.items():
            t, c = values[df.segment == campaign], values[df.segment == CONTROL]
            scale = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2)
            smd = (t.mean() - c.mean()) / scale if scale > 0 else 0.0
            rows.append({"campaign": campaign, "feature": feature, "smd": smd,
                         "absolute_smd": abs(smd), "treatment_mean": t.mean(), "control_mean": c.mean()})
    return pd.DataFrame(rows)


def campaign_effects(df, plan):
    """Full-data RQ1 estimates; no model is involved."""
    validate_analysis_plan(plan)
    rng = np.random.default_rng(plan["seed"] + 10)
    reps = plan["bootstrap_repetitions"]
    spend_draws = {arm: bootstrap_means(df.loc[df.segment == arm, "spend"], reps, rng) for arm in ARMS}
    summary, effects = [], []
    for arm in ARMS:
        group = df[df.segment == arm]
        for outcome in ["visit", "conversion", "spend"]:
            values = group[outcome].to_numpy()
            lo, hi = (percentile_interval(spend_draws[arm]) if outcome == "spend"
                      else wilson_interval(values.sum(), len(values)))
            summary.append({"arm": arm, "outcome": outcome, "n": len(values),
                            "events_or_total_spend": values.sum(), "mean": values.mean(),
                            "ci_low": lo, "ci_high": hi,
                            "ci_method": "arm-stratified percentile bootstrap (2000)" if outcome == "spend"
                                else "Wilson score 95% CI"})
    for campaign in CAMPAIGNS:
        t, c = df[df.segment == campaign], df[df.segment == CONTROL]
        for outcome in ["visit", "conversion", "spend"]:
            if outcome == "spend":
                est = t.spend.mean() - c.spend.mean()
                lo, hi = percentile_interval(spend_draws[campaign] - spend_draws[CONTROL])
            else:
                est, lo, hi = difference_interval(t[outcome], c[outcome])
            effects.append({"campaign": campaign, "outcome": outcome,
                "n_treatment": len(t), "n_control": len(c), "effect": est,
                "ci_low": lo, "ci_high": hi,
                "ci_method": "arm-stratified percentile bootstrap (2000)" if outcome == "spend"
                              else "Newcombe-Wilson independent proportions 95% CI"})
    return pd.DataFrame(summary), pd.DataFrame(effects)


def subgroup_analysis(predictions):
    """Test-only, predeclared purchase groups; means on matching pair samples."""
    rows = []
    for campaign, key in zip(CAMPAIGNS, ["mens", "womens"]):
        pair = predictions[predictions.segment.isin([campaign, CONTROL])]
        for group, frame in pair.groupby("purchase_group", observed=True):
            t = frame.loc[frame.segment == campaign, "visit"].to_numpy()
            c = frame.loc[frame.segment == CONTROL, "visit"].to_numpy()
            estimate, lo, hi = difference_interval(t, c)
            rows.append({"campaign": campaign, "purchase_group": group,
                "n_treatment": len(t), "n_control": len(c), "treatment_rate": t.mean(),
                "control_rate": c.mean(), "observed_uplift": estimate, "ci_low": lo, "ci_high": hi,
                "mean_predicted_uplift": frame[f"uplift_{key}"].mean(),
                "standard_error": np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)),
                "sample": "held-out test treatment-control pair", "ci_method": "Newcombe-Wilson 95%"})
    table = pd.DataFrame(rows)
    contrasts = []
    for campaign in CAMPAIGNS:
        part = table[table.campaign == campaign].set_index("purchase_group")
        for first, second in combinations([g for g in GROUPS if g in part.index], 2):
            a, b = part.loc[first], part.loc[second]
            delta = a.observed_uplift - b.observed_uplift
            se = np.hypot(a.standard_error, b.standard_error)
            contrasts.append({"campaign": campaign, "contrast": f"{first} minus {second}",
                "effect_difference": delta, "ci_low": delta - 1.96 * se, "ci_high": delta + 1.96 * se,
                "p_value": 2 * norm.sf(abs(delta / se)) if se > 0 else 1,
                "interpretation": "Exploratory; CI is pointwise, Holm p adjusted across all six contrasts"})
    contrasts = pd.DataFrame(contrasts)
    contrasts["p_holm_six_contrasts"] = holm_adjust(contrasts.p_value)
    return table, contrasts
