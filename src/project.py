"""Reproducible orchestration; the lock is saved before final test scoring."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd

from .data_analysis import (ARMS, CAMPAIGNS, CONTROL, SOURCE_RELATIVE, audit_tables,
    balance_table, campaign_effects, load_data, make_splits, subgroup_analysis)
from .evaluation import evaluate_ranking
from .configuration import validate_analysis_plan
from .figures import make_figures
from .modeling import fit_tlearner, outcome_diagnostics, tune_on_validation


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def input_fingerprint(root):
    root = Path(root)
    files = [root / SOURCE_RELATIVE, root / "config/analysis_plan.json", root / "config/research_questions.json", *sorted((root / "src").glob("*.py"))]
    hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def save_tables(tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")


def build_findings(root, tables, plan, n_source, n_test):
    research = json.loads((root / "config/research_questions.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "results/metadata/locked_model_plan.json").read_text(encoding="utf-8"))
    return {"title": research["title"], "research_questions": research["research_questions"],
        "sample_size": n_source, "n_test": n_test, "selected_hyperparameters": lock["selected_hyperparameters"],
        "rq1_visit_effects": tables["average_effects"].query("outcome == 'visit'").to_dict("records"),
        "rq2_test_score_tiers": tables["score_tier_uplift"].to_dict("records"),
        "rq3_test_subgroups": tables["subgroup_uplift"].drop(columns=["standard_error"]).to_dict("records"),
        "ranking_evaluation": {"qini_metrics": tables["qini_metrics"].to_dict("records"),
                               "paired_comparisons": tables["qini_paired_differences"].to_dict("records")},
        "outcome_diagnostics": tables["test_outcome_diagnostics"].to_dict("records"),
        "limitations": plan["notes"] + ["One 2008 experiment with two-week follow-up; no external validation.",
            "Score-tier patterns are descriptive, not proof of individual effects or baseline superiority.",
            "Bootstrap intervals condition on fitted models and omit model-selection uncertainty.",
            "No optimal three-action policy or profit claim."]}


def write_manifest(root, tables, source_rows, test_rows, elapsed_seconds, analysis_origin=None):
    root = Path(root)
    output = root / "results"
    fingerprint, input_hashes = input_fingerprint(root)
    figures = {row[extension] for row in tables["figure_catalog"].to_dict("records") for extension in ["png", "pdf"]}
    excluded = {"run_manifest.json", "execution.log", "notebook_execution.json", "verification.json"}
    paths = [p for p in output.rglob("*") if p.is_file() and p.name not in excluded
             and ("figures" not in p.relative_to(output).parts or p.relative_to(root).as_posix() in figures)]
    lock = json.loads((output / "metadata/locked_model_plan.json").read_text(encoding="utf-8"))
    n_main = int(tables["figure_catalog"].analysis_role.eq("main").sum())
    manifest = {"complete": True, "input_fingerprint": fingerprint, "input_hashes": input_hashes,
        "analysis_origin_input_fingerprint": analysis_origin or fingerprint,
        "rq_count": 3, "source_rows": source_rows, "test_rows": test_rows,
        "selected_hyperparameters": lock["selected_hyperparameters"],
        "bootstrap_repetitions": json.loads((root / "config/analysis_plan.json").read_text(encoding="utf-8"))["bootstrap_repetitions"],
        "n_figures": len(tables["figure_catalog"]), "n_main_figures": n_main,
        "n_additional_figures": len(tables["figure_catalog"])-n_main, "n_tables": len(tables),
        "elapsed_seconds": round(elapsed_seconds,2), "complete_utc": datetime.now(timezone.utc).isoformat(),
        "output_hashes": {p.relative_to(root).as_posix(): file_hash(p) for p in paths}}
    write_json(output / "metadata/run_manifest.json", manifest)
    return manifest


def read_results(root):
    root = Path(root)
    path = root / "results/metadata/run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Run python run_project.py first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fingerprint, _ = input_fingerprint(root)
    if fingerprint != manifest["input_fingerprint"] or not manifest.get("complete"):
        raise ValueError("Inputs or analysis code changed; run python run_project.py.")
    for relative, expected in manifest["output_hashes"].items():
        p = root / relative
        if not p.is_file() or file_hash(p) != expected:
            raise ValueError(f"Missing or changed artifact: {relative}.")
    tables = {p.stem: pd.read_csv(p) for p in (root / "results/tables").glob("*.csv")}
    findings = json.loads((root / "results/findings.json").read_text(encoding="utf-8"))
    return tables, findings, manifest


def run_project(root, log=print):
    root = Path(root).resolve()
    plan = json.loads((root / "config/analysis_plan.json").read_text(encoding="utf-8"))
    validate_analysis_plan(plan)
    started = time.perf_counter()
    output = root / "results"
    for name in ["tables", "figures", "predictions", "models", "metadata"]:
        (output / name).mkdir(parents=True, exist_ok=True)
    # Mark an in-progress run explicitly; an old completed cache is not accepted.
    fingerprint, input_hashes = input_fingerprint(root)
    write_json(output / "metadata/run_manifest.json", {"complete": False, "input_fingerprint": fingerprint})
    events = []
    def event(name, **details):
        events.append({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **details})
        write_json(output / "metadata/execution_events.json", events)

    event("analysis_started", input_fingerprint=fingerprint)
    log("1/7 Audit source data and create fixed 60/20/20 splits")
    df = load_data(root, plan)
    tables = audit_tables(df, plan)
    splits, assignments = make_splits(df, plan)
    assignments.to_csv(output / "predictions/split_assignments.csv", index=False)
    tables["split_counts"] = assignments.groupby(["split", "segment"], observed=True).size().rename("n").reset_index()
    tables["split_event_counts"] = pd.concat([
        frame.groupby("segment").agg(n=("visit", "size"), visits=("visit", "sum"), conversions=("conversion", "sum")).reset_index().assign(split=name)
        for name, frame in splits.items()], ignore_index=True)
    # Profile overlap is expected with coarse attributes; row_id disjointness is exact.
    features = plan["features"]
    train_profiles = set(map(tuple, splits["train"][features].to_numpy()))
    tables["profile_overlap_audit"] = pd.DataFrame([{
        "split": name, "n": len(frame),
        "profiles_also_in_train": sum(tuple(row) in train_profiles for row in frame[features].to_numpy()),
        "interpretation": "Shared attribute profiles are not established shared customers; no source customer ID"}
        for name, frame in splits.items()])
    event("split_fixed", n_train=len(splits["train"]), n_validation=len(splits["validation"]), n_test=len(splits["test"]))

    log("2/7 RQ1: covariate balance, outcomes and average effects")
    tables["covariate_balance"] = balance_table(df, plan)
    tables["campaign_summary"], tables["average_effects"] = campaign_effects(df, plan)
    save_tables(tables, output / "tables")

    log("3/7 RQ2: select one shared RF configuration on validation only")
    tuning, val_diagnostics, selected = tune_on_validation(splits["train"], splits["validation"], plan, log)
    tables["validation_tuning"], tables["validation_outcome_diagnostics"] = tuning, val_diagnostics
    development = pd.concat([splits["train"], splits["validation"]]).sort_values("row_id")
    lock = {"selected_hyperparameters": selected, "analysis_plan": plan,
        "selection_sample": "validation only; all six candidates fit on train only",
        "selection_value": float(tuning.loc[tuning.selected, "mean_validation_qini"].iloc[0]),
        "fit_sample": "train plus validation", "n_fit": len(development),
        "input_fingerprint": fingerprint, "source_sha256": input_hashes[SOURCE_RELATIVE],
        "locked_before_final_test_prediction": True,
        "known_prior_information": plan["notes"][3]}
    write_json(output / "metadata/locked_model_plan.json", lock)
    event("model_configuration_locked", selected_hyperparameters=selected)
    log(f"Selected {selected}; refitting all three outcome models on 80% development data")
    learner = fit_tlearner(development, plan, selected)
    joblib.dump(learner, output / "models/tlearner_random_forest.joblib", compress=3)
    metadata = {"features": features, "transformed_features": learner.preprocessor.get_feature_names_out().tolist(),
        "fit_row_counts": learner.fit_row_counts, "parameters": selected,
        "n_estimators_per_arm": plan["n_estimators"], "outcome": "visit", "arm_order": ARMS,
        "prediction_units": "probability; multiply uplift by 100 for percentage points",
        "unknown_categories": "OneHotEncoder handle_unknown=ignore; inspect out-of-domain inputs",
        "source_sha256": input_hashes[SOURCE_RELATIVE]}
    write_json(output / "models/model_metadata.json", metadata)

    log("4/7 Freeze complete: score held-out test, then compute RQ3 and diagnostics")
    event("final_test_scoring_started")
    predicted = learner.predict(splits["test"])
    test = splits["test"].join(predicted)
    test.to_csv(output / "predictions/test_predictions.csv", index=False, encoding="utf-8-sig")
    tables["test_outcome_diagnostics"] = outcome_diagnostics(test, predicted, "held-out test")
    tables["subgroup_uplift"], tables["subgroup_effect_contrasts"] = subgroup_analysis(test)
    tables["predicted_uplift_summary"] = pd.concat([
        test[f"uplift_{key}"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).rename("value").rename_axis("statistic").reset_index().assign(campaign=campaign)
        for campaign, key in zip(CAMPAIGNS, ["mens", "womens"])], ignore_index=True)

    log("5/7 RQ2 held-out score groups and supplementary ranking evaluation")
    tables.update(evaluate_ranking(test, plan, log))
    save_tables(tables, output / "tables")
    event("final_test_evaluation_completed")

    log("6/7 Export scientific figures in PNG and vector PDF")
    tables["figure_catalog"] = make_figures(df, test, tables, output / "figures")
    save_tables({"figure_catalog": tables["figure_catalog"]}, output / "tables")
    findings = build_findings(root, tables, plan, len(df), len(test))
    write_json(output / "findings.json", findings)
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "ipykernel", "IPython"]}
    write_json(output / "metadata/environment.json", {"python": platform.python_version(), "packages": versions})
    elapsed = time.perf_counter() - started
    event("analysis_completed", elapsed_seconds=round(elapsed, 2))
    # Any source modification during a run is surfaced rather than silently cached.
    if input_fingerprint(root)[0] != fingerprint:
        raise RuntimeError("Source/code changed while analysis ran; rerun to establish a consistent artifact set.")
    manifest = write_manifest(root, tables, len(df), len(test), elapsed)
    log(f"7/7 Complete in {elapsed:.1f}s: {len(tables)} tables, {len(tables['figure_catalog'])} figures")
    return tables, findings, manifest
