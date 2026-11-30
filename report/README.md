# PA4 report sources

Upload `pa4_report_overleaf.zip` to Overleaf (New Project → Upload Project) and compile `main.tex` with pdfLaTeX (BibTeX runs automatically).

| Path | Contents |
|---|---|
| `main.tex` | Report (8 pages of main text, then references and a structured appendix) |
| `references.bib` | Bibliography (`plainnat`) |
| `neurips_2026.sty` | Course NeurIPS style, used with the `[preprint]` option |
| `figures/*.pdf` | All figures, vector PDF, produced only by `make_figures.py` |
| `tables/*.tex` | All numeric tables, produced only by `make_tables.py` |
| `make_figures.py` | Builds every figure with matplotlib from `../results/task{1,2,3}` |
| `make_tables.py` | Builds every table from `../results/task{1,2,3}` |

## Regenerating figures and tables

From the repository root, with the result folders present under `results/`:

```bash
pip install matplotlib numpy scipy
python report/make_figures.py   # writes report/figures/*.pdf and prints the calibration correlations
python report/make_tables.py    # writes report/tables/*.tex
```

No figure or table value is typed by hand. The only statistics these scripts compute are the paired bootstrap intervals of HellaSwag changes against FP16 in Table 1 and Figure 1(c) (seed 6304, 2,000 resamples over the saved per-example scores) and the correlations quoted in Figure 9's caption. Every other value is read directly from the saved result files.

Figures are drawn at their printed width (5.5 in), so the 7–8 pt figure text appears at that size on the page.
