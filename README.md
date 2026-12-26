# Bayesian inference for ice-driven sea level change

Part III research project by Thomas Holland, Department of Earth Sciences, University of Cambridge. Supervised by David Al-Attar.

This project presents a method for understanding ice-driven sea level change using satellite altimetry. Sea level (**SL**) is the difference in elevation between the sea surface and the solid Earth surface, whereas satellite altimeters measure sea surface height (**SSH**), the elevation of the sea surface above a reference ellipsoid. When an ice sheet loses mass, the gravitational field is perturbed and the solid Earth deforms, so the changes in SL and SSH differ. The pattern of change depends on where the ice was lost, and is known as a sea level fingerprint.

Traditional methods for estimating global mean sea level change use SSH change as a proxy for SL change. However, this neglects the full physics and introduces an error that varies with the source of the ice melt. This project quantifies that error, then takes a more principled approach: a Bayesian inversion that recovers the spatial pattern of ice thickness change from altimetry using the full sea level physics, with uncertainty quantified throughout.

![World map of SSH change minus SL change, with the largest values in the ocean around southern Greenland](docs/greenland_error.png)

*SSH change minus SL change for ice loss in southern Greenland. The proxy error is largest close to the ice loss and changes sign in the far field.*

The full report is available as a [smaller PDF](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-05/report-250dpi.pdf) (3 MB, May 2026) or at [full resolution](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-06/report.pdf) (73 MB, June 2026, with an updated title page). There is also a [poster](https://github.com/0thomasholland/Part_III_Project/releases/tag/poster-2025-12).

## Key results

**The proxy error is source-dependent.** For uniform melt and the standard altimetry latitude range of 60–75°, the error in global mean sea level change is:

| Source of melt | Error |
| --- | --- |
| Greenland | 5.8–8.2% underestimation |
| East Antarctica | 0–2% underestimation |
| West Antarctica | 2.3% overestimation to 0.5% underestimation |

This means that no single scalar factor can correct for it, as the correction would itself depend on the unknown distribution of ice change. See [notebook 02](notebooks/02%20-%20Major%20Sources.ipynb) and [`work/01_major_source`](work/01_major_source/).

**The Bayesian inversion gives better-calibrated uncertainties.** Across 261 synthetic twin experiments, 60.5% of true values fall within one posterior standard deviation, compared to 14.6% under the proxy method. For comparison, about 68% would be expected from perfectly calibrated Gaussian uncertainties. See [`work/07_implementing_inversion/error/single case`](work/07_implementing_inversion/error/single%20case/).

**Competing signals can be disentangled.** Changes in ice thickness, firn (the porous layer of compacted snow above the ice) and ocean dynamic topography are entangled in altimetry observations. A joint inversion of SSH altimetry, ice altimetry and GRACE gravity data recovers all three in synthetic tests, although firn is recovered less well in some regions and the ocean dynamic change is smoother than the true field. Knock-out tests show that each data type contributes non-redundant information. See [`work/14_grace_joint_inversion`](work/14_grace_joint_inversion/).

**The joint inversion can be made cheaper without approximation.** Factorising the joint forward operator means the fingerprint is solved once rather than three times, reducing the time for each iteration by a factor of three. See [`factored_forward_operator.py`](src/project/factored_forward_operator.py).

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

The inversions are implemented using [`pygeoinf`](https://github.com/da380/pygeoinf), for Bayesian inference on function spaces, and [`pyslfp`](https://github.com/da380/pyslfp), for the sea level physics.
