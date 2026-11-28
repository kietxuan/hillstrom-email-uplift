"""Integration verification of saved results, model contracts and source identity."""
from pathlib import Path
import json
import sys
import unicodedata
import numpy as np
import pandas as pd
import joblib
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.project import read_results, write_json
from src.data_analysis import CAMPAIGNS, CONTROL, SOURCE_RELATIVE
from src.metrics import qini_score
from src.configuration import validate_analysis_plan


def main():
    tables, findings, manifest = read_results(ROOT)
    checks = []
    def check(name, condition):
        if not bool(condition):
            raise AssertionError(name)
        checks.append(name)
    plan = json.loads((ROOT / "config/analysis_plan.json").read_text(encoding="utf-8"))
    validate_analysis_plan(plan)
    check("method settings match the supported research design", True)
    assignments = pd.read_csv(ROOT / "results/predictions/split_assignments.csv")
    check("64,000 unique row assignments, none lost or repeated", len(assignments) == assignments.row_id.nunique() == 64000)
    check("60/20/20 split counts", assignments.split.value_counts().to_dict() == {"train": 38400, "validation": 12800, "test": 12800})
    prediction = pd.read_csv(ROOT / "results/predictions/test_predictions.csv")
    check("only test rows were evaluated", set(prediction.row_id) == set(assignments.query("split == 'test'").row_id))
    events = json.loads((ROOT / "results/metadata/execution_events.json").read_text())
    order = [event["event"] for event in events]
    check("configuration lock precedes test prediction", order.index("model_configuration_locked") < order.index("final_test_scoring_started"))
    tuning = tables["validation_tuning"]
    selected = tuning[tuning.selected].iloc[0]
    check("one candidate selected by maximum mean validation Qini", tuning.selected.sum() == 1 and np.isclose(selected.mean_validation_qini, tuning.mean_validation_qini.max()))
    learner = joblib.load(ROOT / "results/models/tlearner_random_forest.joblib")
    check("final models trained on development rows only", sum(learner.fit_row_counts.values()) == 51200)
    check("seven pre-campaign features only", len(learner.feature_columns) == 7 and not set(learner.feature_columns) & {"segment", "visit", "conversion", "spend", "row_id"})
    # Recompute feature-only inference on a manageable subset and compare to stored scores.
    fresh = learner.predict(prediction.iloc[:100])
    for column in fresh:
        check(f"saved predictions match feature-only inference: {column}", np.allclose(fresh[column], prediction.iloc[:100][column], atol=1e-12, rtol=1e-10))
    for key in ["control", "mens", "womens"]:
        check(f"probability bounds: {key}", prediction[f"p_{key}"].between(0, 1).all())
    for key in ["mens", "womens"]:
        check(f"uplift is the probability difference: {key}", np.allclose(prediction[f"uplift_{key}"], prediction[f"p_{key}"] - prediction.p_control))
    changed_outcomes = prediction.iloc[:100].copy()
    changed_outcomes[["visit", "conversion", "spend"]] = -999
    check("inference is independent of supplied outcomes", np.allclose(learner.predict(changed_outcomes), fresh))
    for campaign, key in zip(CAMPAIGNS, ["mens", "womens"]):
        pair = prediction[prediction.segment.isin([campaign, CONTROL])]
        y, t = pair.visit, pair.segment.eq(campaign).astype(int)
        actual = qini_score(y, pair[f"uplift_{key}"], t)
        saved = tables["qini_metrics"].query("campaign == @campaign and method == 'T-Learner'").normalized_qini.iloc[0]
        check(f"Qini recomputes from held-out scores: {key}", np.isclose(actual, saved, atol=1e-12))
        end = tables["top_fraction_uplift"].query("campaign == @campaign and fraction == 1")
        expected = pair.loc[t.astype(bool), "visit"].mean() - pair.loc[~t.astype(bool), "visit"].mean()
        check(f"all targeting strategies agree at 100%: {key}", np.allclose(end.observed_uplift, expected))
    random = tables["qini_metrics"].query("method == 'Random targeting'")
    check("expected random coefficient is exactly zero", np.allclose(random.normalized_qini, 0))
    sub = tables["subgroup_uplift"]
    check("three nonempty purchase-history groups per campaign", len(sub) == 6 and (sub[["n_treatment", "n_control"]] > 0).all().all())
    intervals = [("average_effects", "effect"), ("subgroup_uplift", "observed_uplift"),
                 ("score_tier_uplift", "observed_uplift"), ("qini_metrics", "normalized_qini"),
                 ("qini_paired_differences", "qini_difference"), ("top_fraction_uplift", "observed_uplift")]
    for name, estimate in intervals:
        table = tables[name]
        check(f"finite estimates and ordered CI: {name}", np.isfinite(table[[estimate, "ci_low", "ci_high"]]).all().all() and (table.ci_low <= table.ci_high).all())
    for row in tables["figure_catalog"].itertuples():
        with Image.open(ROOT / row.png) as image:
            check(f"nonblank readable PNG dimensions: {row.figure}", image.width >= 1000 and image.height >= 500 and image.convert("L").getextrema()[0] < 100)
        check(f"vector PDF present: {row.figure}", (ROOT / row.pdf).stat().st_size > 1000)
    research = json.loads((ROOT / "config/research_questions.json").read_text(encoding="utf-8"))
    check("exactly three linked research questions", [r["id"] for r in research["research_questions"]] == ["RQ1", "RQ2", "RQ3"])
    check("saved findings contain the current research questions", findings["research_questions"] == research["research_questions"])
    questions = [question["english"] for question in research["research_questions"]]
    check("research questions contain normalized English text only", all(
        text.isascii() and text.isprintable() and text == unicodedata.normalize("NFC", text)
        for text in questions) and all("vietnamese" not in question for question in research["research_questions"]))
    catalog = tables["figure_catalog"]
    main_catalog = catalog[catalog.analysis_role.eq("main")].sort_values("figure_order")
    additional_catalog = catalog[catalog.analysis_role.eq("supplementary")].sort_values("figure_order")
    check("nine analysis figures in the declared order", main_catalog.figure.tolist() == research["analysis_figures"])
    check("three additional figures in the declared order", additional_catalog.figure.tolist() == research["additional_figures"])
    check("no separate fourth research question in figure catalog", not catalog.research_question.eq("RQ4").any())
    for filename, role, expected_images in [("01_analysis.ipynb", "main", 9),
                                             ("02_additional_results.ipynb", "supplementary", 3)]:
        notebook_path = ROOT / "notebooks" / filename
        check(f"notebook present: {filename}", notebook_path.exists())
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        check(f"notebook executed with no stored errors: {role}", all(c["execution_count"] is not None for c in code_cells) and not any(o.get("output_type") == "error" for c in code_cells for o in c["outputs"]))
        png_count = sum("image/png" in o.get("data", {}) for c in code_cells for o in c["outputs"])
        check(f"expected embedded figure count: {role}", png_count == expected_images)
        if role == "main":
            details = nb.get("metadata", {}).get("hillstrom", {})
            source = "\n".join("".join(c["source"]) for c in code_cells)
            check("main notebook contains the complete research analysis", details.get("role") == "research_analysis")
            for operation in ["load_data(", "make_splits(", "fit_tlearner(", "tune_on_validation(", "learner.predict(", "difference_interval(", "qini_score(", "subgroup_analysis("]:
                check(f"reproducible analysis step present in notebook: {operation}", operation in source)
            check("training executes directly in main notebook", "RECOMPUTE_TRAINING" not in source)
    provenance_path = ROOT / "results/metadata/provenance.json"
    if provenance_path.exists():
        from src.project import file_hash
        previous = json.loads(provenance_path.read_text(encoding="utf-8"))
        # A full future rerun legitimately writes a new lock and event timestamps.
        # Compare the frozen original only while this run still reuses that origin.
        if manifest.get("analysis_origin_input_fingerprint") == previous["original_analysis_input_fingerprint"]:
            check("numerical analysis artifacts preserved during reorganization",
                  all((ROOT / path).is_file() and file_hash(ROOT / path) == expected
                      for path, expected in previous["preserved_artifact_hashes"].items()))
    record = {"passed": True, "check_count": len(checks), "checks": checks,
              "source_sha256": manifest["input_hashes"][SOURCE_RELATIVE],
              "scope": "mathematical/inference/artifact checks; image layout also reviewed separately"}
    write_json(ROOT / "results/metadata/verification.json", record)
    print(f"Passed {len(checks)} integration checks.")


if __name__ == "__main__":
    main()
