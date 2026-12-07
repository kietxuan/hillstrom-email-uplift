# Heterogeneous Email Effects on Website Visits

Nguyễn Xuân Kiệt · Student ID: 11247306 · Class: AI66A

This Data Visualization final project uses the Hillstrom (2008) randomized email experiment, containing 64,000 customer records assigned to No Email, Men's Email, or Women's Email. The primary outcome is a website visit within two weeks of the campaign (`visit`). The central technique is a **T-Learner with three Random Forest outcome models**.

## Research questions

1. **RQ1 — Explore:** How do website visit outcomes differ across the three randomized email groups?
2. **RQ2 — Apply and check:** Can a T-Learner identify customer groups with larger incremental visit effects on held-out data?
3. **RQ3 — Explain:** How do predicted and observed email effects vary across purchase-history groups?

## Project structure

```text
config/          Research questions and analysis settings
data/raw/        Original, unmodified source CSV
notebooks/       Main analysis and additional results, with saved outputs
report/          IEEE paper, LaTeX source, figures, and supporting tables
src/             Data processing, modeling, evaluation, and visualization
scripts/         Notebook execution and result verification
presentation/    15-minute slides, worked teaching figures, and their builders
tests/           Metric, configuration, and artifact checks
results/
  figures/       9 main and 3 additional figures, in PNG and PDF
  tables/        Data-audit tables and analysis results
  models/        Fitted model and feature/configuration metadata
  predictions/   Split assignments and held-out test predictions
  metadata/      Environment, execution history, manifest, and checks
  findings.json  Structured summary of the findings
```

Start with the [main notebook](notebooks/01_analysis.ipynb) for the complete analysis. The [additional-results notebook](notebooks/02_additional_results.ipynb) covers `conversion`, `spend`, and predefined targeting fractions. Both notebooks include tables, figures, and interpretations. The [method walkthrough](notebooks/03_method_walkthrough.ipynb) explains RF probabilities, T-Learner subtraction, and Qini with clearly labeled illustrative examples and one actual saved-model case; it does not refit the model.

The [15-minute presentation](presentation/hillstrom_15min.html) runs offline with keyboard-controlled step reveals. Its [PDF version](presentation/Hillstrom_15min.pdf) contains 15 main slides and four Q&A appendices, including a problem and research-question overview and an explicit conclusion with limitations. [Presentation build instructions](presentation/BUILD.md) describe the editable Canva source and teaching figures.

## Reproduction

Use Python 3.11 and run the commands from the directory containing this file. Package versions for the saved analysis are recorded in [environment.json](results/metadata/environment.json).

```powershell
python -m pip install -r requirements.txt
python run_project.py --use-cache
```

`--use-cache` verifies the source data, analysis code, and saved result files. To rerun the complete analysis from the CSV:

```powershell
python run_project.py
python scripts/run_notebooks.py
python scripts/check_project.py
python -m unittest discover -s tests -v
```

The manifest hashes exact file bytes. `.gitattributes` preserves the stored line endings so that a Git checkout or GitHub ZIP download retains the original source and result hashes. Keep this file when copying or distributing the project.

The pipeline refits the models, performs 2,000 bootstrap replicates, and exports the results. The main notebook also tunes, fits, and predicts in memory, checking agreement with the saved artifacts; it reuses the bootstrap confidence intervals computed by the pipeline. In VS Code/Jupyter, select the environment containing the required packages and choose **Run All**. Run the pipeline before executing the notebooks whenever the source data or analysis code changes.

The method settings in `config/analysis_plan.json` describe a fixed research design: `visit`, 95% confidence intervals, the Qini reference convention permitting negative effects, a 60/20/20 split, 2,000 bootstrap replicates, and the specified evaluation rules. `src/configuration.py` rejects unsupported values before computation. Changes to the research design require corresponding changes to the calculations and documentation.

The paper is available at [report/report.pdf](report/report.pdf), with compilation instructions in [report/BUILD.md](report/BUILD.md).

## Findings and interpretation

Both campaigns increase average website visits relative to No Email: approximately **7.66 percentage points** for Men's Email and **4.52 percentage points** for Women's Email. Women's observed effects separate more clearly across test score tiers. Qini evaluation does not establish a consistent T-Learner advantage over both random targeting and the history rule. Purchase-history comparisons show only partial agreement between predicted and observed subgroup effects.

The fixed split allocates 60% to training, 20% to validation, and 20% to testing. A shared configuration is selected using validation Qini and then refitted on the 80% development sample. Test outcomes do not select model settings or targeting cutoffs. Full-data summaries were available during exploration; the study was not preregistered. Confidence intervals are mainly pointwise, and bootstrap evaluation keeps the fitted model fixed. There are no individual-effect labels, external validation, or profit/optimal-policy claims.

The [figure catalog](results/tables/figure_catalog.csv) records captions and export paths. The [manifest](results/metadata/run_manifest.json) contains SHA-256 hashes of the data, code, and artifacts. [Provenance](results/metadata/provenance.json) records the numerical artifacts retained during project maintenance.

## References

- Hillstrom (2008), [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).
- Künzel et al. (2019), [Meta-learners for estimating heterogeneous treatment effects](https://arxiv.org/abs/1706.03461).
- [scikit-learn RandomForestClassifier](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
- [Normalized Qini definition](https://www.uplift-modeling.com/en/latest/api/metrics/qini_auc_score.html).

Source CSV: `data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`. SHA-256: `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`.
