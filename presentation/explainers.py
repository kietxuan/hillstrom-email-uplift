"""Teaching figures and worked examples; never fit or select a model.

Illustrative data live here, outside the scientific analysis pipeline. Saved
held-out results and fitted-model predictions are explicitly marked as such.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data_analysis import ARMS, CAMPAIGNS, CONTROL
from src.metrics import qini_curve
from src.project import read_results

NAVY, TEAL, PURPLE, GRAY = "#142F43", "#006E91", "#864A9F", "#727B86"
PALE, ORANGE = "#F4F7FA", "#C77612"
ARM_COLORS = [GRAY, TEAL, PURPLE]
ARM_NAMES = ["No Email", "Men's Email", "Women's Email"]


def teaching_cases():
    """Hypothetical probabilities, not observations or saved RF predictions."""
    return pd.DataFrame([
        {"customer": "A", "p_control": .78, "p_mens": .80, "p_womens": .79},
        {"customer": "B", "p_control": .10, "p_mens": .30, "p_womens": .18},
    ]).assign(uplift_mens=lambda d: d.p_mens-d.p_control,
              uplift_womens=lambda d: d.p_womens-d.p_control)


def teaching_qini():
    """Three tied score blocks, with both arms in every completed block."""
    d = pd.DataFrame({
        "customer": [f"C{i:02d}" for i in range(1, 13)],
        "score": np.repeat([.30, .15, .02], 4),
        "treatment": [1, 0, 1, 0] * 3,
        "visit": [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1],
    })
    x, gain = qini_curve(d.visit, d.score, d.treatment)
    points = []
    for k, g in zip(x[1:], gain[1:]):
        part = d.iloc[:int(k)]
        t, c = part[part.treatment.eq(1)], part[part.treatment.eq(0)]
        points.append({"selected": int(k), "fraction": float(k/len(d)),
                       "n_treatment": len(t), "n_control": len(c),
                       "visits_treatment": int(t.visit.sum()),
                       "visits_control": int(c.visit.sum()), "gain": float(g)})
    return d, pd.DataFrame(points)


def saved_model_walkthrough(root=ROOT):
    """Choose the smallest held-out row_id, without looking at its outcome."""
    root = Path(root)
    model = joblib.load(root / "results/models/tlearner_random_forest.joblib")
    test = pd.read_csv(root / "results/predictions/test_predictions.csv")
    case = test.sort_values("row_id", kind="stable").iloc[[0]]
    matrix = model.preprocessor.transform(case[model.feature_columns])
    scores = model.predict(case).iloc[0]
    features = list(model.preprocessor.get_feature_names_out())
    tree_rows, path_rows = [], []
    for arm, label, key in zip(ARMS, ARM_NAMES, ["control", "mens", "womens"]):
        forest = model.models[arm]
        for i, tree in enumerate(forest.estimators_):
            p = float(tree.predict_proba(matrix)[0, 1])
            tree_rows.append({"arm": arm, "tree": i+1, "probability": p})
        current = np.array([r["probability"] for r in tree_rows if r["arm"] == arm])
        if not np.isclose(current.mean(), scores[f"p_{key}"], atol=1e-12):
            raise AssertionError("Forest prediction must equal mean tree probability.")
        tree = forest.estimators_[0]
        node = 0
        while tree.tree_.children_left[node] != tree.tree_.children_right[node]:
            j = tree.tree_.feature[node]
            value, threshold = float(matrix[0, j]), float(tree.tree_.threshold[node])
            left = value <= threshold
            path_rows.append({"arm": label, "node": int(node), "feature": features[j],
                              "value": value, "threshold": threshold,
                              "branch": "left (<=)" if left else "right (>)"})
            node = int(tree.tree_.children_left[node] if left else tree.tree_.children_right[node])
        leaf_values = tree.tree_.value[node, 0].astype(float)
        leaf_probability = float(leaf_values[1] / leaf_values.sum())
        if not np.isclose(leaf_probability, tree.predict_proba(matrix)[0, 1]):
            raise AssertionError("Leaf class proportion must match tree probability.")
        path_rows.append({"arm": label, "node": node, "feature": "LEAF", "value": leaf_probability,
                          "threshold": None,
                          "branch": f"bootstrap-weighted probability; {int(tree.tree_.n_node_samples[node])} distinct in-bag rows"})
    actual = {"row_id": int(case.row_id.iloc[0]),
              "selection": "smallest held-out row_id, independent of outcomes and scores",
              "features": case[model.feature_columns].iloc[0].to_dict(),
              "encoded_features": dict(zip(features, matrix[0].tolist())),
              "predictions": scores.to_dict(), "trees_per_arm": 300,
              "interpretation": "Fitted-model estimates, not observed individual treatment effects"}
    return actual, pd.DataFrame(tree_rows), pd.DataFrame(path_rows)


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "text.color": NAVY, "axes.labelcolor": NAVY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "pdf.fonttype": 42})


def save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(directory / f"{stem}.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def method_figure(directory):
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set(xlim=(0, 12.5), ylim=(0, 7)); ax.axis("off")
    def box(x, y, w, h, text, color=PALE, size=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.04",
                                   facecolor=color, edgecolor="#CAD5DF", linewidth=.8))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": NAVY})
    ax.text(.15, 6.8, "TRAINING: separate observed groups", weight="bold", fontsize=14)
    for i, (name, color) in enumerate(zip(ARM_NAMES, ARM_COLORS)):
        x = .2+4.15*i
        box(x, 5.35, 3.5, .9, f"{name} rows\nPre-campaign X + observed visit")
        arrow((x+1.75, 5.3), (x+1.75, 4.9))
        box(x+.45, 4.05, 2.6, .8, f"{name} RF\n300 trees")
        ax.plot([x+.15, x+3.35], [4.02, 4.02], color=color, lw=3)
    ax.text(.15, 3.35, "PREDICTION: the same customer under every condition", weight="bold", fontsize=14)
    box(.2, 1.55, 2.15, 1.15, "Same customer X\nFeatures only")
    arrow((2.4, 2.12), (2.95, 2.12))
    for i, (name, p, color) in enumerate(zip(ARM_NAMES, ["10%", "30%", "18%"], ARM_COLORS)):
        y = 2.75-i*.88
        box(3, y-.4, 3.1, .75, f"{name} RF:  {p}")
        ax.plot([3.05, 3.05], [y-.32, y+.27], color=color, lw=4)
    arrow((6.2, 2.12), (6.8, 2.12))
    box(6.9, 1.45, 5.15, 1.35,
        "Men's uplift: 30% - 10% = 20 pp\n\nWomen's uplift: 18% - 10% = 8 pp", size=12)
    ax.text(.2, .42, "Illustrative probabilities. Each person has only one observed outcome.", fontsize=11)
    ax.text(.2, .05, "Select settings on validation; refit on 80% development data; evaluate on 20% test.", fontsize=11)
    save(fig, directory, "tlearner_training_prediction")


def response_figure(directory):
    d = teaching_cases()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for i, row in d.iterrows():
        axes[0].barh(i+.14, row.p_control*100, height=.25, color=GRAY, label="No Email" if i == 0 else None)
        axes[0].barh(i-.14, row.p_mens*100, height=.25, color=TEAL, label="Men's Email" if i == 0 else None)
        axes[0].text(row.p_mens*100+1.5, i-.14, f"{row.p_mens*100:.0f}%", va="center")
        axes[0].text(row.p_control*100+1.5, i+.14, f"{row.p_control*100:.0f}%", va="center")
        axes[1].barh(i, row.uplift_mens*100, height=.38, color=TEAL)
        axes[1].text(row.uplift_mens*100+.5, i, f"+{row.uplift_mens*100:.0f} pp", va="center")
    axes[0].set(xlim=(0, 100), yticks=[0, 1], yticklabels=["Customer A", "Customer B"], xlabel="Predicted visit probability (%)", title="A has the higher response probability")
    axes[0].legend(loc="lower right")
    axes[1].set(xlim=(0, 25), yticks=[0, 1], yticklabels=["Customer A", "Customer B"], xlabel="Email minus No Email (pp)", title="B has the larger incremental effect")
    for ax in axes: ax.invert_yaxis()
    fig.suptitle("Illustrative example: probabilities and uplift answer different questions", fontsize=14)
    fig.tight_layout()
    save(fig, directory, "response_vs_uplift")


def rf_figure(directory):
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set(xlim=(0, 12), ylim=(0, 5)); ax.axis("off")
    def text_box(x, y, text, w=2.7, h=.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.05", facecolor=PALE, edgecolor="#CAD5DF"))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=11)
    text_box(.1, 3.7, "Customer B\nrecency = 3 months")
    text_box(.1, 2.3, "recency <= 6 months?")
    text_box(.1, .65, "Leaf: 30 visits / 100 rows\nTree probability = 30%")
    for y1, y2 in [(3.7, 3.02), (2.3, 1.4)]:
        ax.annotate("", xy=(1.45, y2), xytext=(1.45, y1), arrowprops={"arrowstyle": "->", "color": NAVY})
    ax.text(1.65, 1.85, "Yes", fontsize=11)
    ax.plot([3.3, 3.3], [.3, 4.5], color="#CAD5DF")
    ax.text(4, 4.25, "Combine tree probabilities", weight="bold", fontsize=14)
    for i, p in enumerate([28, 30, 32]):
        text_box(4+2.35*i, 2.5, f"Tree {i+1}\n{p}%", w=1.9, h=1)
    text_box(4.55, .75, "Mean = (28% + 30% + 32%) / 3 = 30%", w=6.3, h=.8)
    ax.text(4, .15, "Project: 300 trees per arm; only 3 shown here", fontsize=11)
    ax.text(.1, 4.75, "Illustrative tree and probabilities", fontsize=12, weight="bold")
    save(fig, directory, "random_forest_mechanism")


def qini_figures(directory):
    d, points = teaching_qini()
    x = np.r_[0, points.fraction]*100
    y = np.r_[0, points.gain]
    for stage in range(1, 4):
        fig, (tokens, ax) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.25, 1]})
        tokens.set(xlim=(0, 4), ylim=(-.2, 3.8)); tokens.axis("off")
        for i, row in d.iterrows():
            col, r = i % 4, i//4
            selected = i < stage*4
            color = TEAL if row.treatment else GRAY
            tokens.scatter(col+.35, 2.8-r, s=650, marker="s" if row.treatment else "o", color=color, alpha=1 if selected else .15)
            tokens.text(col+.35, 2.8-r, str(row.visit), color="white" if selected else GRAY, ha="center", va="center", weight="bold")
            tokens.text(col+.35, 2.38-r, row.customer, ha="center", fontsize=10)
        tokens.text(0, 3.5, "Highest predicted score first", weight="bold")
        tokens.text(0, -.05, "Square: email   Circle: control   Number: observed visit", fontsize=10)
        ax.plot(x, y[-1]*x/100, color=GRAY, ls="--", label="Expected random")
        ax.plot(x[:stage+1], y[:stage+1], color=TEAL, marker="o", lw=2.5, label="Illustrative ranking")
        ax.set(xlim=(0, 100), ylim=(0, 2.8), xlabel="Selected pair sample (%)", ylabel="Adjusted incremental visits")
        row = points.iloc[stage-1]
        ax.text(3, 2.58, f"Selected {int(row.selected)}/12: gain = {row.gain:.0f}")
        ax.legend(loc="lower right", fontsize=10)
        fig.suptitle("Illustrative Qini construction: observed outcomes evaluate a predicted ranking", fontsize=13)
        fig.tight_layout()
        save(fig, directory, f"qini_step_{stage}")


def build(root=ROOT):
    root = Path(root)
    read_results(root)  # Reject stale or modified scientific artifacts.
    setup()
    output = root / "presentation"
    figures, data_dir = output / "figures", output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    method_figure(figures)
    response_figure(figures)
    rf_figure(figures)
    qini_figures(figures)
    actual, trees, paths = saved_model_walkthrough(root)
    toy, points = teaching_qini()
    teaching_cases().to_csv(data_dir / "illustrative_customers.csv", index=False)
    toy.to_csv(data_dir / "illustrative_qini_customers.csv", index=False)
    points.to_csv(data_dir / "illustrative_qini_points.csv", index=False)
    trees.to_csv(data_dir / "actual_customer_tree_probabilities.csv", index=False)
    paths.to_csv(data_dir / "actual_customer_tree_paths.csv", index=False)
    (data_dir / "actual_customer.json").write_text(json.dumps(actual, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Built teaching figures, illustrative data, and an actual held-out model walkthrough. No model refit.")
    return actual


if __name__ == "__main__":
    build()
