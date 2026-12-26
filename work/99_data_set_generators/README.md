# Altimetry data

The processed fields used by the ocean dynamics prior are tracked in `src/pyslfp_extras/data/altimetry/`.

Scripts that use observed altimetry also need `data/duacs/duacs_annual.nc`, which is not tracked:

- `07_implementing_inversion/true_data`
- `10_time_series_inversion`
- `04_other_signal_effects/rms_duacs.py` (run this one from the repository root)

To create it, with a free [Copernicus Marine](https://marine.copernicus.eu) account:

```bash
uv run copernicusmarine login
cd work/99_data_set_generators
uv run python download_DUACS.py
mkdir -p ../../data/duacs
mv duacs_annual.nc ../../data/duacs/
```

The script downloads monthly data for 1993–2024. It also writes large monthly `.npz` files to `src/pyslfp_extras/data/altimetry/`, which Git ignores, and leaves the tracked files there unchanged.
