# Hillstrom Research Paper

## Contents

- `report.pdf`: the compiled paper for reading and printing.
- `report.tex`: the main LaTeX source, using the IEEEtran conference class, A4 paper, and two columns.
- `author.tex`: the author information, maintained separately.
- `references.bib`: the BibTeX bibliography, formatted with IEEEtran.
- `figures/`: five vector PDF figures from the verified analysis.
- `tables/`: ten original CSV tables supporting the numerical claims in the paper.

The paper follows the IEEE conference-style format required by the course, with a maximum of 3,000 words for the main text, excluding references and appendices.

## Reading and editing

Open `report.pdf` directly; LaTeX is not required for reading it. To edit the paper, upload the complete ZIP to Overleaf, select `report.tex` as the main document, and choose **XeLaTeX** as the compiler. Preserve the `figures` directory.

The author information in `author.tex` is **Nguyễn Xuân Kiệt**, student ID **11247306**, class **AI66A**. Edit this file separately if the author information changes.

## Local compilation

With TeX Live or MiKTeX and IEEEtran installed, run these commands from this directory:

```text
xelatex report.tex
bibtex report
xelatex report.tex
xelatex report.tex
```

Alternatively, use Tectonic:

```text
tectonic report.tex
```

Required packages: `fontspec`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `cite`, `stfloats`, and `hyperref`. TeX Gyre Termes supports the author's diacritics and provides Times-style typography suitable for the IEEE paper. Compiling the paper does not require refitting the model. Figures and tables are copied unchanged from the project results.

## Format and sources

- [IEEE Author Center: Authoring Tools and Templates](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/).
- Course requirement: an IEEE conference-style research paper with no more than 3,000 main-text words; references and appendices are excluded from this limit.

Data and method sources are cited in the paper and `references.bib`. The complete analysis code is in the main Hillstrom project directory. This ZIP contains the paper and the resources needed to compile it and inspect its supporting results.
