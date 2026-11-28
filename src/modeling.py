"""Three outcome models, validation-only selection, and feature-only inference."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from .data_analysis import ARMS, CAMPAIGNS, CONTROL
from .configuration import validate_analysis_plan
from .metrics import qini_score


@dataclass
class FittedTLearner:
    preprocessor: ColumnTransformer
    models: dict
    feature_columns: list
    parameters: dict
    fit_row_counts: dict

    def predict(self, frame):
        """Only pre-campaign features are read, even if frame has outcomes."""
        missing = set(self.feature_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing inference features: {sorted(missing)}")
        features = frame[self.feature_columns]
        if features.isna().any().any():
            raise ValueError("Inference features have missing values; the training data had none.")
        matrix = self.preprocessor.transform(features)
        result = pd.DataFrame(index=frame.index)
        for arm, suffix in zip(ARMS, ["control", "mens", "womens"]):
            model = self.models[arm]
            positive_index = np.flatnonzero(model.classes_ == 1)
            if len(positive_index) != 1:
                raise ValueError(f"Model for {arm} was not trained with both outcome classes.")
            result[f"p_{suffix}"] = model.predict_proba(matrix)[:, positive_index[0]]
        for key in ["mens", "womens"]:
            result[f"uplift_{key}"] = result[f"p_{key}"] - result.p_control
        return result


def fit_tlearner(frame, plan, parameters):
    validate_analysis_plan(plan)
    encoder = ColumnTransformer([
        ("numeric", "passthrough", plan["numeric_features"]),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         plan["categorical_features"]),
    ], remainder="drop", verbose_feature_names_out=False)
    matrix = encoder.fit_transform(frame[plan["features"]])
    models, counts = {}, {}
    for i, arm in enumerate(ARMS):
        mask = frame.segment.eq(arm).to_numpy()
        model = RandomForestClassifier(
            n_estimators=plan["n_estimators"], max_features=plan["max_features"],
            n_jobs=plan["n_jobs"], random_state=plan["seed"] + 100 + i,
            criterion="gini", bootstrap=True, class_weight=None, **parameters)
        model.fit(matrix[mask], frame.loc[mask, "visit"])
        models[arm], counts[arm] = model, int(mask.sum())
    return FittedTLearner(encoder, models, plan["features"], parameters, counts)


def outcome_diagnostics(frame, predicted, sample):
    rows = []
    for arm, key in zip(ARMS, ["control", "mens", "womens"]):
        mask = frame.segment.eq(arm)
        y, p = frame.loc[mask, "visit"], predicted.loc[mask, f"p_{key}"]
        rows.append({"sample": sample, "arm": arm, "n": len(y), "visit_rate": y.mean(),
            "mean_predicted_probability": p.mean(), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]), "roc_auc": roc_auc_score(y, p)})
    return pd.DataFrame(rows)


def tune_on_validation(train, validation, plan, log=print):
    validate_analysis_plan(plan)
    rows, diagnostic_rows = [], []
    candidates = list(product(plan["candidate_max_depth"], plan["candidate_min_samples_leaf"]))
    for candidate, (depth, leaf) in enumerate(candidates, 1):
        parameters = {"max_depth": depth, "min_samples_leaf": leaf}
        log(f"Validation candidate {candidate}/{len(candidates)}: depth={depth}, leaf={leaf}")
        learner = fit_tlearner(train, plan, parameters)
        predicted = learner.predict(validation)
        result = {"candidate": candidate, **parameters}
        scores = []
        for campaign, key in zip(CAMPAIGNS, ["mens", "womens"]):
            mask = validation.segment.isin([campaign, CONTROL])
            score = qini_score(validation.loc[mask, "visit"], predicted.loc[mask, f"uplift_{key}"],
                               validation.loc[mask, "segment"].eq(campaign).astype(int))
            result[f"validation_qini_{key}"] = score
            scores.append(score)
        result["mean_validation_qini"] = float(np.mean(scores))
        diag = outcome_diagnostics(validation, predicted, "validation: fit on train only")
        diag["candidate"] = candidate
        diagnostic_rows.append(diag)
        rows.append(result)
    tuning = pd.DataFrame(rows)
    if not np.isfinite(tuning.mean_validation_qini).all():
        raise ValueError("Undefined validation Qini; investigate before accessing test.")
    # Deterministic tie order favors shallower trees, then larger leaves.
    ranked = tuning.sort_values(["mean_validation_qini", "max_depth", "min_samples_leaf"],
                                ascending=[False, True, False], kind="stable")
    best_row = ranked.iloc[0]
    best = {key: int(best_row[key]) for key in ["max_depth", "min_samples_leaf"]}
    tuning["selected"] = tuning.candidate.eq(int(best_row.candidate))
    return tuning, pd.concat(diagnostic_rows, ignore_index=True), best
