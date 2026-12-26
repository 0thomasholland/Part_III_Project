# Bayesian inference for ice-driven sea level change

Thomas Holland's Part III research project at the Department of Earth Sciences, University of Cambridge, supervised by David Al-Attar.

Satellite altimetry estimates of global mean sea level change usually treat sea surface height change as a proxy for sea level change. This project measures the bias that causes, then replaces the proxy with a Bayesian inversion that uses the full sea level fingerprint physics. It is built on [`pygeoinf`](https://github.com/da380/pygeoinf) (Bayesian inverse problems on Hilbert spaces) and [`pyslfp`](https://github.com/da380/pyslfp) (sea level fingerprints).

**Read the report: [outputs/report/report.pdf](outputs/report/report.pdf)**

## Findings

- The proxy's bias depends on where ice is melting, so no single correction factor can remove it:

  | Source of melt | Error in global mean sea level change |
  | --- | --- |
  | Greenland | underestimated by about 5.8–8.2% |
  | East Antarctica | underestimated by about 0.5–2% |
  | West Antarctica | overestimated by about 1–2% |

- In 261 synthetic twin experiments, the true value fell within one standard deviation of the estimate 60.5% of the time for the Bayesian inversion, and 14.6% for the proxy.
- Ice thickness change, firn compaction and ocean dynamic topography can be separated by inverting altimetry over the ocean and ice together with GRACE gravity data. These tests also use synthetic observations.
- Factorising the joint forward operator cuts its computational cost by a factor of three without approximation.

## Repository layout

| Path | Contents |
| --- | --- |
| [`notebooks/`](notebooks/) | Nine notebooks covering the main methods and figures, in order |
| [`src/project/`](src/project/) | Forward operators, including the factored joint operator, plus plotting and statistics helpers |
| [`src/pyslfp_extras/`](src/pyslfp_extras/) | Ice sheet, firn and ocean dynamics priors, altimetry sampling and sea level operators |
| [`src/pygeoinf_extras/`](src/pygeoinf_extras/) | Point-averaging operators, plots and statistics for Gaussian measures |
| [`work/`](work/) | Numbered experiment scripts, roughly in the order they were developed |
| [`da_work/`](da_work/) | Random field examples from the supervisor |
| [`outputs/report/`](outputs/report/) | LaTeX source, figures and PDF of the report |
| [`outputs/poster/`](outputs/poster/) | Conference poster, its figures and supplementary plots |
| [`log.md`](log.md) | Development log |

### Experiments

| Directory in `work/` | Topic |
| --- | --- |
| `00_whole_ice_sheets` to `03_major_source_mixing` | Error in the proxy, by ice source, altimetry resolution and mixture of sources |
| `04_other_signal_effects` | Ocean dynamic topography |
| `05_learning_inversions` | Small `pygeoinf` examples |
| `06_altimetry_sampling` | Satellite-style sampling of gridded fields |
| `07_implementing_inversion` | Ice-only inversion of synthetic and observed altimetry, and [batch sensitivity runs](work/07_implementing_inversion/error/sensitivity_runner/README.md) |
| `08_joint_inversion`, `08a_small_joint_inversion` | Joint inversion for ice, firn and ocean dynamics |
| `09_ice_depth_profiles`, `11_realistic_ice` | Ice density profiles and thickness-dependent ice and firn priors |
| `10_time_series_inversion` | Inversion of an altimetry time series |
| `12_gmsl_averaging_comparison` | Methods of averaging sea level over the ocean |
| `13_knockout_test` | Joint inversion with each data source removed in turn |
| `14_grace_joint_inversion` | Joint inversion with GRACE, and its knockout tests |
| `15_regional_comparison` | Greenland and Antarctica compared |
| `99_data_set_generators` | Altimetry download and processing |
| `99_plotting` | Report figures, exported from the notebooks |
| `figure_generation` | Poster figures |

## Setup

Large files (PDFs, images and `.npz` data) are stored with [Git LFS](https://git-lfs.com), so install it before cloning.

The project needs Python 3.14, [`uv`](https://docs.astral.sh/uv/) and GMT (used by `pygmt`). The Nix flake provides `uv`, GMT and TeX Live:

```bash
nix develop    # or `direnv allow`, to load it automatically
uv sync
```

Without Nix, install `uv` and GMT yourself, then run `uv sync`.

## Running the code

Start with the notebooks:

```bash
uv run jupyter notebook notebooks/
```

The scripts in `work/` are research code, not a single pipeline. Most read and write files relative to the current directory, so run each from its own folder unless noted:

```bash
cd work/12_gmsl_averaging_comparison
uv run python gmsl_averaging_comparison.py
```

This example takes about a minute and saves two PDFs in the same folder.

Some things to know before running them:

- Many scripts save to a `figs/` or `figures/` folder that must already exist.
- The high-resolution inversions are slow.
- The poster scripts that import `Part_III_Project` use an earlier version of the package and no longer run.

### Altimetry data

The processed fields used by the ocean dynamics prior are included. The scripts that use observed altimetry (`07_implementing_inversion/true_data`, `10_time_series_inversion` and `04_other_signal_effects/rms_duacs.py`) also need `data/duacs/duacs_annual.nc`, which is not tracked. To create it, with a free [Copernicus Marine](https://marine.copernicus.eu) account:

```bash
uv run copernicusmarine login
cd work/99_data_set_generators
uv run python download_DUACS.py
mkdir -p ../../data/duacs
mv duacs_annual.nc ../../data/duacs/
```

The script downloads monthly data for 1993–2024. It also writes large monthly `.npz` files to `src/pyslfp_extras/data/altimetry/`, which Git ignores, and leaves the tracked files there unchanged.

Run `rms_duacs.py` from the repository root.

### Building the report

```bash
cd outputs/report
latexmk -pdf report.tex
```

This overwrites the tracked `report.pdf`. [`copy_report_pdfs.sh`](copy_report_pdfs.sh) copies every PDF under `work/` and `notebooks/figures/` into the report's figures folder, overwriting files with the same name.
