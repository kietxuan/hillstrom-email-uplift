# Teaching presentation

The presentation contains **15 main slides (14 minutes 30 seconds target)** and **four Q&A appendices**. Visible slide text is English. Presenter notes and the personal study materials are Vietnamese.

The main talk introduces each technique through its definition, purpose, mechanism, and output. RF receives 95 seconds and T-Learner 130 seconds. RQ2 uses connected score-tier plots; RQ3 uses horizontal intervals for unordered purchase-history categories. Detailed tuning and uncertainty calculations stay in Q&A and the research notebooks.

Editable Canva version: [Hillstrom Email Uplift](https://www.canva.com/d/XllnGESJmuZHeUL). Earlier designs are preserved.

- `hillstrom_15min.html`: self-contained offline presentation with keyboard-controlled reveals and a moving customer-ranking example. Open it in a browser. Right Arrow or Space advances one reveal; Left Arrow goes back; Home returns to the cover. No internet connection is required.
- `Hillstrom_15min.pdf`: vector PDF, with each page showing its complete state. The cover includes a clickable GitHub source-code link. Page 2 states the problem and all three research questions. Page 14 summarizes conclusions and limitations. Finish the main talk at page 15, which contains only "Thank You For Listening". The offline HTML follows the same layout.
- `canva_import.html`: static, annotated pages for editable Canva import, including presenter notes. Browser event handlers and reveal animation do not transfer through Canva's document import.
- `slide_manifest.json`: page titles, timings, reveal counts, and presenter notes.
- `slide_edits.json`: the copy and layout refinements shared by the Canva presentation and local exports, including the full research title and the plain closing slide.
- `figures/`: labeled teaching diagrams in PNG and vector PDF.
- `data/`: hypothetical teaching cases and a deterministic example from the actual saved model. File names explicitly distinguish `illustrative_` and `actual_` data.

## Rebuild

Run from the project root using the same Python environment as the analysis:

```powershell
python presentation/explainers.py
python presentation/build_presentation.py
```

For the optional local PDF export, install `reportlab` in that environment, then run:

```powershell
python presentation/build_presentation.py --pdf
```

The builder reads Vietnamese notes from `study/LOI_THUYET_TRINH_15_PHUT.md`. If personal study material is excluded from a Git checkout, the committed `slide_manifest.json` supplies the same notes as a fallback. The two research notebooks and fitted analysis do not depend on presentation files.

`notebooks/03_method_walkthrough.ipynb` explains the figures, verifies the arithmetic, and traces an actual held-out record through all three fitted forests. It never fits or selects a model. All original analysis artifacts stay in `results/`; teaching exports stay here and do not change the analysis manifest.

## Interpretation

The A/B probabilities, 30/100 leaf, three illustrative trees, and 12-record Qini example are hypothetical. They explain mechanics and are not experimental findings. The actual customer is the smallest held-out `row_id`, selected without outcomes or scores. `row_id` is a source-row position, not a verified customer identifier.

The three RFs learn separately from their randomized arms. During inference, the same X enters all three models. Their probability differences form the T-Learner scores. Choosing the largest probability and the largest uplift relative to the same control gives the same action for one customer without costs or constraints. The project checks campaign-specific rankings and group effects, rather than validating an optimal three-action or profit-maximizing policy.

The visual design follows the existing Hillstrom Canva deck's restrained academic layout and blue/purple campaign palette. All local charts and diagrams use positioned text and shapes derived from saved CSV data, rather than screenshots of results. Offline reveals support the live explanation; the PDF provides a complete static version.
