"""config/release.yml must name a source, licence and attribution for every published group,
and must not cover Synoptic, whose terms were not reviewed for redistribution."""

import sys

import pytest
import yaml

from peters_dome import common

sys.path.insert(0, str(common.ROOT / "scripts"))
from hf_metadata import source_for

CFG = yaml.safe_load((common.ROOT / "config/release.yml").read_text())

PUBLISHED = [
    "stations/seismic", "stations/seismic_lp", "stations/seismic_continuous", "stations/infrasound",
    "rasters/sar/sentinel1_rtc", "rasters/optical/sentinel2", "rasters/optical/landsat",
    "rasters/topography/copdem", "rasters/topography/arcticdem_mosaic", "rasters/topography/arcticdem_strips",
    "rasters/topography/setsm_post_event", "rasters/glacier/itslive_velocity", "rasters/soil/soilgrids",
    "rasters/met/era5", "rasters/met/era5_land", "vectors/glacier/rgi", "vectors/glacier/glims",
    "vectors/glacier/glathida", "vectors/geology/units", "vectors/geology/contacts_faults",
    "vectors/landslide_outlines", "model/force_published", "model/shaltop", "model/atmosphere_profiles", "datacube",
    # v2.0: gaia-cli groups and the convert envelopes
    "waveforms/seismic", "waveforms/seismic/50hz", "waveforms/seismic/channels", "waveforms/infrasound",
    "waveforms/seismic/envelope_1-5hz", "waveforms/infrasound/envelope_0.5-5hz",
    "dem/cop30", "rasters/era5", "rasters/sentinel1-rtc", "rasters/sentinel2",
]


@pytest.mark.parametrize("group", PUBLISHED)
def test_every_group_has_terms(group):
    src = source_for(group, CFG["sources"])
    assert all(src.get(k) for k in ("source", "license", "attribution", "checked"))


def test_store_name_matches_store():
    from pathlib import PurePosixPath

    assert PurePosixPath(CFG["store"]).name == CFG["store_name"]
    assert CFG["store_name"] != "peters_dome.zarr" or CFG["version"] == "v1.0"   # v1.0's folder is never overwritten


def test_envelopes_are_derived_not_raw():
    assert "Derived" in source_for("waveforms/seismic/envelope_1-5hz", CFG["sources"])["source"]
    assert "raw counts" in source_for("waveforms/seismic/50hz", CFG["sources"])["source"]


def test_longest_prefix_wins():
    assert "seismic_lp" not in source_for("stations/seismic", CFG["sources"])["source"]
    assert "IU" in source_for("stations/seismic_lp", CFG["sources"])["source"]


def test_synoptic_is_not_publishable():
    with pytest.raises(KeyError):
        source_for("stations/synoptic", CFG["sources"])


def test_config_edits_mark_the_build_dirty():
    from hf_metadata import BUILD_INPUTS

    assert {"config", "src", "scripts"} <= set(BUILD_INPUTS)


def test_gaia_cli_provenance_follows_the_pin():
    import re
    import tomllib

    from hf_metadata import gaia_cli_rev

    pin = tomllib.loads((common.ROOT / "pyproject.toml").read_text())["tool"]["pixi"]["pypi-dependencies"]["gaia-cli"]
    assert gaia_cli_rev() == pin["rev"] and re.fullmatch(r"[0-9a-f]{7,40}", gaia_cli_rev())
