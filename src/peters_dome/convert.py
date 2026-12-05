"""Convert: the curated Peters Dome store = the gaia-cli staged store + what the 3D atlas needs.

gaia-cli only retrieves (gaia-hazlab/gaia-cli#88, #89). Its ``stage-event`` workflow staged
``examples/peters-dome.yaml`` to Kopah. This event-specific step, in this repository, copies that store
and appends two kinds of groups gaia-cli does not stage:

- the USGS data release (doi:10.5066/P13WIS6X), unmodified, with ``release.py``:
  ``model/force_published``, ``model/shaltop``, ``rasters/topography/setsm_post_event``,
  ``vectors/landslide_outlines``
- band-passed envelopes of every waveform channel at 1 sample/s, in physical units:
  ``waveforms/seismic/envelope_1-5hz``, ``waveforms/infrasound/envelope_0.5-5hz``

then rewrites the consolidated metadata so viewers that read it (zarrita, xarray) see the new groups.

    peters-dome convert fetch       # copy the staged store (586 MB) to data/peters_dome_curated.zarr
    peters-dome convert run         # append the release and envelope groups, reconsolidate

``notebooks/convert.ipynb`` walks through the same steps with a quick look at each new group.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from gaia_cli import io as gio
from scipy.signal import butter, sosfiltfilt

from . import common
from .params import Output, Overwrite, SkipExisting
from .release import GROUPS as RELEASE_GROUPS
from .release import stage_release

log = logging.getLogger(__name__)

STAGED = "https://s3.kopah.uw.edu/gaia-scratch/gaia-cli/github-workflows/peters-dome/peters-dome.zarr"
CURATED = "data/peters_dome_curated.zarr"
BANDS = {"seismic": (1.0, 5.0), "infrasound": (0.5, 5.0)}   # Hz; the bands of Toney et al. (2026) figures
TAPER_S = 20.0                                             # s of cosine taper at each end of a trace
METHOD = ("demean, cosine taper of 20 s at each end, 4th-order Butterworth band-pass "
          "(scipy.signal.butter(4, band, 'bandpass'), sosfiltfilt: zero phase), "
          "RMS in 1 s bins x sqrt(2) (the mean Hilbert envelope of a narrow-band signal), "
          "divided by the channel's overall sensitivity; the tapered seconds are NaN")


def _str(a) -> np.ndarray:
    """zarr returns NumPy StringDType for vlen-utf8; xarray coordinates want object strings."""
    return np.array([str(x) for x in a], dtype=object)


def envelope_group(kind: str) -> str:
    lo, hi = BANDS[kind]
    return f"waveforms/{kind}/envelope_{lo:g}-{hi:g}hz"


def taper(nt: int) -> np.ndarray:
    """Half-cosine ramp of nt samples: 0 at the trace edge, exactly 1 at its inner end."""
    return 0.5 - 0.5 * np.cos(np.pi * np.arange(nt) / (nt - 1))


def envelope(x: np.ndarray, fs: float, band: tuple[float, float], taper_s: float = TAPER_S) -> np.ndarray:
    """Envelope of one trace at 1 sample/s. NaN samples are gaps (filled with the mean before filtering).
    Returns float32 of length floor(len(x) / fs); bin k covers [k, k+1) s from the first sample.

    fs must be a whole number of samples per second (gaia-cli names rate groups by it: 20hz, 40hz, ...), so
    every 1 s bin holds the same samples; the band's upper edge is capped at 0.45 fs and must stay above
    its lower edge. Either violation raises ValueError rather than binning or filtering wrongly."""
    if fs <= 0 or abs(fs - round(fs)) > 1e-9:
        raise ValueError(f"fs = {fs} Hz is not a whole number of samples per second")
    lo, hi = band[0], min(band[1], 0.45 * fs)
    if not 0 < lo < hi:
        raise ValueError(f"band {band} Hz is empty at fs = {fs} Hz (upper edge capped at {0.45 * fs:g} Hz)")
    x = np.asarray(x, dtype="float64").copy()
    good = np.isfinite(x)
    x = np.where(good, x - (x[good].mean() if good.any() else 0.0), 0.0)
    nt = min(round(taper_s * fs), x.size // 4)
    if nt > 1:
        w = taper(nt)
        x[:nt] *= w
        x[x.size - nt:] *= w[::-1]
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    step = int(fs)                                  # validated above: a whole number
    nb = y.size // step
    e = np.sqrt(2 * np.mean(y[: nb * step].reshape(nb, step) ** 2, axis=1)).astype("float32")
    edge = int(np.ceil(taper_s))
    e[:edge] = np.nan
    e[max(0, nb - edge):] = np.nan
    return e


def envelopes(store: str, kind: str) -> xr.Dataset:
    """Envelopes of every channel with data in ``waveforms/<kind>``, on one 1 s grid from the window start.
    The per-channel ``time_offset`` (under 10 ms here) is ignored at this resolution."""
    ch = xr.open_zarr(store, group=f"waveforms/{kind}/channels", consolidated=False).load()
    sites = xr.open_zarr(store, group=f"waveforms/{kind}/sites", consolidated=False).load()
    dist = dict(zip(_str(sites["site"].values), sites["distance_km"].values))
    band = BANDS[kind]
    rows, names, t0, nb = [], [], None, None
    for grp in sorted({g for g in _str(ch["group"].values) if g}):
        ds = xr.open_zarr(store, group=f"waveforms/{kind}/{grp}", consolidated=False)
        fs = float(grp.removesuffix("hz"))
        t0 = ds["time"].values[0] if t0 is None else t0
        for i, name in enumerate(ds["channel"].values):
            e = envelope(ds["counts"].isel(channel=i).values, fs, band)
            rows.append(e)
            names.append(str(name))
        nb = min(len(r) for r in rows)
        log.info("envelopes: %s %s, %d channels", kind, grp, ds.sizes["channel"])
    meta = ch.sel(channel=names)
    sens = meta["sensitivity"].values
    env = np.stack([r[:nb] for r in rows]) / sens[:, None]
    units, site = str(meta["sensitivity_units"].values[0]), _str(meta["site"].values)
    time = t0 + (np.arange(nb) * 1000 + 500).astype("timedelta64[ms]")
    da = xr.DataArray(env.astype("float32"), dims=("channel", "time"), name="envelope",
                      coords={"channel": names, "time": time, "site": ("channel", site),
                              "code": ("channel", _str(meta["code"].values)),
                              "distance_km": ("channel", np.array([dist[s] for s in site], "float32"))},
                      attrs={"long_name": f"{kind} envelope, {band[0]:g}-{band[1]:g} Hz", "units": units,
                             "band_hz": list(band), "method": METHOD})
    ds = da.to_dataset()
    ds.attrs.update(common.provenance(
        derived_from=f"waveforms/{kind}/<rate>hz/counts and waveforms/{kind}/channels/sensitivity of this store",
        processing="peters_dome.convert.envelopes (gaia-hazlab/gaia-peters-dome)"))
    return ds


def fetch(output_path: Output = CURATED, source: str = STAGED, overwrite: Overwrite = False):
    """Copy the gaia-cli staged store from Kopah (anonymous, byte for byte) to OUTPUT."""
    from obstore.store import S3Store

    out = Path(output_path)
    if out.exists() and not overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to copy again")
    host, _, key = source.removeprefix("https://").partition("/")
    bucket, _, prefix = key.partition("/")
    s3 = S3Store(bucket, endpoint=f"https://{host}", skip_signature=True, region="us-east-1")
    keys = [o["path"] for batch in s3.list(prefix=prefix) for o in batch]

    def get(k: str) -> int:
        dst = out / k.removeprefix(prefix).lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = bytes(s3.get(k).bytes())
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        return len(data)

    with ThreadPoolExecutor(8) as pool:
        total = sum(pool.map(get, keys))
    log.info("fetch: %d objects, %.0f MB from %s to %s", len(keys), total / 1e6, source, out)


def run(output_path: Output = CURATED, overwrite: Overwrite = False, skip_existing: SkipExisting = False):
    """Append the USGS release groups and the waveform envelopes to OUTPUT (a copy of the staged store),
    then reconsolidate its metadata."""
    stage_release(output_path=output_path, overwrite=overwrite, skip_existing=skip_existing)
    for kind in BANDS:
        group = envelope_group(kind)
        if common.check_group(output_path, group, overwrite, skip_existing):
            common.write_group(envelopes(output_path, kind), output_path, group, overwrite)
    # the same store handle as common.write_group, so an s3:// output works as well as a local path
    store = gio._zarr_store_for_path(output_path)
    root = zarr.open_group(store, mode="r+")
    ev = common.event()
    root.attrs.update({
        # the event facts a viewer quotes (config/event.yml, each with its source there)
        **{f"event_{k}": str(v) for k, v in ev["event"].items()},
        "paper_doi": ev["references"]["paper_doi"], "data_release_doi": ev["references"]["data_release_doi"],
        "gaia-peters-dome:curated": datetime.now(UTC).isoformat(timespec="seconds"),
        "gaia-peters-dome:derived_from": STAGED,
        "gaia-peters-dome:added_groups": [*RELEASE_GROUPS.values(), *(envelope_group(k) for k in BANDS)],
    })
    zarr.consolidate_metadata(store)
    log.info("convert: %s reconsolidated", output_path)
