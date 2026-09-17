# Paper working directory

This directory contains the working manuscript and research-planning material for
the climate-remap project.

- `manuscript.tex` is the compilable manuscript driver.
- `sections/` contains manuscript sections.
- `outline.md` is the detailed, editable paper and experiment outline.
- `experiments/` contains detailed protocols, development results, and
  experiment-specific decisions.
- `literature_review.tex` is an intentionally informal literature notebook.
- `references.bib` contains shared bibliography entries.

Build both LaTeX documents with:

```bash
make
```

The PDFs and LaTeX auxiliary files are ignored. The source files are intended to
be version controlled.

Several items are deliberately marked `AUTHOR TODO` or `RESULTS TO BE COMPLETED`.
The Gulf Stream experiment uses repository files named `GulfStream_grid0.h5m`
through `GulfStream_grid3.h5m`; confirm their provenance before submission.
