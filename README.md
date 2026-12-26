# Bayesian inference for ice-driven sea level change

Thomas Holland's Part III research project at the Department of Earth Sciences, University of Cambridge, supervised by David Al-Attar.

Satellites measure the height of the sea surface from a fixed reference. Sea level is the height of the sea surface above the solid Earth. Melting ice changes the Earth's gravity field and deforms the crust, so the two change by different amounts, but estimates of global mean sea level change often treat them as equal.

This project measures the resulting error. It then uses a Bayesian inversion to estimate ice change, and the sea level change it causes, with the full physics included.

![World map of the error, largest in the ocean around southern Greenland](docs/greenland_error.png)

*Sea surface height change minus sea level change, for ice loss in southern Greenland.*

**Read the report:** [PDF, 3 MB](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-05/report-250dpi.pdf) (May 2026) or [full resolution, 73 MB](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-06/report.pdf) (June 2026, updated title page). There is also a [poster](https://github.com/0thomasholland/Part_III_Project/releases/tag/poster-2025-12).

## Findings

- **The error depends on where ice is melting**, so no single correction can remove it. For uniform melt, with satellite coverage reaching 60–75° latitude ([notebook 02](notebooks/02%20-%20Major%20Sources.ipynb), [code](work/01_major_source/)):

  | Source of melt | Error in global mean sea level change |
  | --- | --- |
  | Greenland | 5.8–8.2% too low |
  | East Antarctica | 0–2% too low |
  | West Antarctica | from 2.3% too high to 0.5% too low |

- **The inversion gives more reliable uncertainties.** In 261 synthetic experiments, the true value was within one standard deviation of the estimate 60.5% of the time, against 14.6% for the usual method. Ideal uncertainties would give about 68% ([code and results](work/07_implementing_inversion/error/single%20case/)).
- **Overlapping signals can be separated.** Combining altimetry over the ocean and ice with GRACE satellite gravity data separates changes in ice thickness, firn (compacted snow) and ocean dynamics in synthetic tests ([code](work/14_grace_joint_inversion/)).
- **The joint calculation is three times cheaper** when its forward operator is factorised, with no approximation ([code](src/project/factored_forward_operator.py)).

## Repository layout

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/) | Nine notebooks explaining the methods, in order. Notebook 08 was saved without its inversion results |
| [`src/`](src/) | Reusable code: `project` (forward operators and plots), `pyslfp_extras` (ice, firn and ocean priors, altimetry sampling) and `pygeoinf_extras` (statistics and plots for Gaussian measures) |
| [`work/`](work/) | Numbered experiments, with an [index](work/README.md) |
| [`report/`](report/) | LaTeX source of the report, and [how each figure was made](report/FIGURES.md) |
| [`poster/`](poster/) | Poster source and figures |
| [`docs/log.md`](docs/log.md) | Development log |

## Setup

Large files are stored with [Git LFS](https://git-lfs.com), so install it before cloning. The project needs Python 3.14 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter notebook notebooks/
```

The Nix flake provides `uv` and TeX Live. Use `nix develop`, or `direnv allow` to load it automatically.

See [`work/README.md`](work/README.md) for running the experiments and [`report/README.md`](report/README.md) for building the report.

The code is built on [`pygeoinf`](https://github.com/da380/pygeoinf) (Bayesian inverse problems on Hilbert spaces) and [`pyslfp`](https://github.com/da380/pyslfp) (sea level physics).
