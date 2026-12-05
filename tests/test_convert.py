"""Offline checks for peters_dome.convert: the envelope of one trace, and the group names the atlas reads."""

import numpy as np
import pytest

from peters_dome import convert

FS = 50.0


def sine(f, amp=1000.0, seconds=120):
    t = np.arange(int(seconds * FS)) / FS
    return amp * np.sin(2 * np.pi * f * t)


def test_in_band_sine_reads_its_amplitude():
    e = convert.envelope(sine(3.0), FS, (1.0, 5.0))
    assert e.shape == (120,)
    assert abs(np.nanmedian(e) - 1000) < 30


def test_out_of_band_sines_are_suppressed():
    for f in (0.1, 15.0):
        assert np.nanmax(convert.envelope(sine(f), FS, (1.0, 5.0))) < 50, f


def test_tapered_seconds_are_nan_and_the_rest_finite():
    e = convert.envelope(sine(3.0), FS, (1.0, 5.0))
    assert np.isnan(e[:20]).all() and np.isnan(e[-20:]).all()
    assert np.isfinite(e[20:-20]).all()


def test_gaps_do_not_blow_up():
    x = sine(3.0)
    x[1000:1500] = np.nan                                 # the int32 fill value decodes to NaN
    assert np.nanmax(convert.envelope(x, FS, (1.0, 5.0))) < 1500


def test_offset_does_not_leak():
    e = convert.envelope(sine(3.0) + 2e6, FS, (1.0, 5.0))  # raw counts sit on a large offset
    assert abs(np.nanmedian(e) - 1000) < 30


def test_group_names():
    assert convert.envelope_group("seismic") == "waveforms/seismic/envelope_1-5hz"
    assert convert.envelope_group("infrasound") == "waveforms/infrasound/envelope_0.5-5hz"


def test_non_integer_rate_is_refused():
    with pytest.raises(ValueError, match="whole number"):
        convert.envelope(sine(3.0), 49.5, (1.0, 5.0))


def test_empty_band_is_refused():
    with pytest.raises(ValueError, match="empty"):
        convert.envelope(sine(3.0), 2.0, (1.0, 5.0))          # upper edge capped at 0.9 Hz, below 1 Hz


def test_taper_runs_from_zero_to_one():
    for nt in (2, 5, 1000):
        w = convert.taper(nt)
        assert w[0] == 0 and w[-1] == 1 and np.all(np.diff(w) > 0)
