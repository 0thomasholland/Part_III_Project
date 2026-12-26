# Report

To build it, with TeX Live installed:

```bash
cd report
latexmk -pdf report.tex
```

This overwrites the tracked `report.pdf`.

[`FIGURES.md`](FIGURES.md) lists the script behind each figure. `copy_figures.sh` copies every PDF under `work/` and `notebooks/figures/` into `figures/`, overwriting files with the same name.
