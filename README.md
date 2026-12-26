# Bayesian inference for ice-driven sea level change

Part III research project by Thomas Holland, supervised by David Al-Attar.

This project presents a method for understanding ice-driven sea level change using satellite altimetry. Sea level (**SL**) is the difference in elevation between the sea surface and the solid Earth surface, whereas satellite altimeters measure sea surface height (**SSH**), the elevation of the sea surface above a reference ellipsoid. When an ice sheet loses mass, the gravitational field is perturbed and the solid Earth deforms, so the changes in SL and SSH differ. The pattern of change depends on where the ice was lost, and is known as a sea level fingerprint.

<img src="docs/sl_and_ssh.png" alt="Diagram of a satellite above the ocean, showing SL measured from the crust and SSH measured from the reference ellipsoid" width="50%">

<img src="docs/fingerprint.png" alt="Diagram of an ice load on the coast before and after melting, showing the crust rebounding, sea level falling nearby and rising far away" width="50%">

*The sea level fingerprint of ice loss. Close to the ice, the crust rebounds and the weaker gravitational attraction lowers SL, while SL rises in the far field. GMSL is global mean sea level.*

Traditional methods for estimating global mean sea level change use SSH change as a proxy for SL change. However, this neglects the full physics and introduces an error that varies with the source of the ice melt. This project quantifies that error, then takes a more principled approach: a Bayesian inversion that recovers the spatial pattern of ice thickness change from altimetry using the full sea level physics, with uncertainty quantified throughout.

<img src="docs/greenland_error.png" alt="World map of SSH change minus SL change, with the largest values in the ocean around southern Greenland" width="50%">

*SSH change minus SL change for ice loss in southern Greenland. The proxy error is largest close to the ice loss and changes sign in the far field.*

The full report is available as a [smaller PDF](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-06/report-small.pdf) (9 MB) or at [full resolution](https://github.com/0thomasholland/Part_III_Project/releases/download/report-2026-06/report.pdf) (73 MB). There is also a [poster](https://github.com/0thomasholland/Part_III_Project/releases/tag/poster-2025-12).

## Key results

**The proxy error is source-dependent.** For uniform melt and the standard altimetry latitude range of 60–75°, the error in global mean sea level change is:

| Source of melt | Error |
| --- | --- |
| Greenland | 5.8–8.2% underestimation |
| East Antarctica | 0–2% underestimation |
| West Antarctica | 2.3% overestimation to 0.5% underestimation |

<img src="docs/proxy_error.png" alt="Line graph of relative error against altimetry latitude range for Greenland, East Antarctica and West Antarctica" width="50%">

*Relative error of the proxy method against altimetry latitude range, for uniform melt from Greenland (GIS), East Antarctica (EAIS) and West Antarctica (WAIS). The shaded band is 60–75°.*

This means that no single scalar factor can correct for it, as the correction would itself depend on the unknown distribution of ice change. See [notebook 02](notebooks/02%20-%20Major%20Sources.ipynb) and [`work/01_major_source`](work/01_major_source/).

**The Bayesian inversion gives better-calibrated uncertainties.** Across 261 synthetic twin experiments, 60.5% of true values fall within one posterior standard deviation, compared to 14.6% under the proxy method. For comparison, about 68% would be expected from perfectly calibrated Gaussian uncertainties. See [`work/07_implementing_inversion/error/single case`](work/07_implementing_inversion/error/single%20case/).

<img src="docs/greenland_true.png" alt="Map of the true ice thickness change over Greenland in a synthetic test" width="49%"> <img src="docs/greenland_recovered.png" alt="Map of the ice thickness change recovered by the inversion, with a similar pattern to the true map" width="49%">

*Synthetic test of the inversion over Greenland: true ice thickness change (left) and posterior expectation recovered from SSH altimetry alone (right). Red is thickening and blue is thinning, on the same scale in both maps.*

<img src="docs/z_scores.png" alt="Distributions of z-scores, narrow for the Bayesian inversion and wide for the proxy method" width="50%">

*Distribution of z-scores across the 261 experiments. The proxy method underestimates its uncertainty, giving a much wider spread.*

**Competing signals can be disentangled.** Changes in ice thickness, firn (the porous layer of compacted snow above the ice) and ocean dynamic topography are entangled in altimetry observations. A joint inversion of SSH altimetry, ice altimetry and GRACE gravity data recovers all three in synthetic tests, although firn is recovered less well in some regions and the ocean dynamic change is smoother than the true field. Knock-out tests show that each data type contributes non-redundant information. See [`work/14_grace_joint_inversion`](work/14_grace_joint_inversion/).

<img src="docs/joint_inversion.png" alt="Six world maps comparing true and recovered ice, firn and ocean dynamic topography change" width="50%">

*Joint inversion of synthetic data: true change (left) and posterior expectation (right) for ice thickness, firn thickness and ocean dynamic topography (ODT).*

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
