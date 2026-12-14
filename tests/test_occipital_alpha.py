"""Tests on synthetic signals. No EEG recordings are needed."""
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import occipital_alpha as oa

SFREQ = 250.0


def make_raw(alpha_uv, seed=0, seconds=240, names=("Fz", "O1", "Oz", "O2"), boundaries=()):
    """1/f-like noise (about 2 uV RMS) plus a 10 Hz sine of known amplitude on every channel."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SFREQ)
    freqs = np.fft.rfftfreq(n, 1 / SFREQ)
    scale = np.zeros_like(freqs)
    scale[1:] = freqs[1:] ** -0.5
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal((len(names), n))) * scale, n)
    noise *= 2.0 / noise.std(axis=1, keepdims=True)
    data = noise + alpha_uv * np.sin(2 * np.pi * 10 * np.arange(n) / SFREQ)
    raw = mne.io.RawArray(data * 1e-6, mne.create_info(list(names), SFREQ, "eeg"), verbose="ERROR")
    if boundaries:
        raw.set_annotations(mne.Annotations(boundaries, 0, "boundary"))
    return raw


def test_band_power_of_flat_spectrum():
    freqs = np.arange(1, 40.25, 0.25)
    assert oa.band_power(freqs, np.full_like(freqs, 2.0), 8, 13) == pytest.approx(10.0)


def test_band_power_rejects_empty_band():
    with pytest.raises(ValueError):
        oa.band_power(np.array([1.0, 2.0]), np.ones(2), 8, 13)


def test_psd_recovers_sine_power_in_microvolts():
    # A sine of amplitude A has power A^2 / 2.
    epochs, _ = oa.make_epochs(make_raw(alpha_uv=10))
    freqs, psd = oa.occipital_psd(epochs)
    assert oa.band_power(freqs, psd, 8, 13) == pytest.approx(50, rel=0.05)


def test_epochs_use_only_occipital_channels():
    epochs, _ = oa.make_epochs(make_raw(5))
    assert epochs.ch_names == ["O1", "Oz", "O2"]


def test_epochs_spanning_boundaries_are_dropped():
    epochs, candidates = oa.make_epochs(make_raw(5, boundaries=(61.0, 122.0)))
    assert candidates == 60
    assert len(epochs) == 58


def test_missing_channel_is_an_error():
    with pytest.raises(ValueError, match="Oz"):
        oa.make_epochs(make_raw(5, names=("Fz", "O1", "O2")))


def test_too_short_recording_is_an_error():
    with pytest.raises(ValueError, match="usable epochs"):
        oa.make_epochs(make_raw(5, seconds=60))


def test_model_finds_alpha_peak():
    epochs, _ = oa.make_epochs(make_raw(5))
    frequency, height = oa.alpha_peak(oa.fit_spectrum(*oa.occipital_psd(epochs)))
    assert frequency == pytest.approx(10, abs=0.5)
    assert height > 0.5


def test_no_alpha_peak_without_oscillation():
    epochs, _ = oa.make_epochs(make_raw(0))
    _, height = oa.alpha_peak(oa.fit_spectrum(*oa.occipital_psd(epochs)))
    assert np.isnan(height) or height < 0.2


def make_records(ec_uv, eo_uv, n=3):
    return [{"EC": oa.measure(oa.make_epochs(make_raw(ec_uv, 2 * i))[0]),
             "EO": oa.measure(oa.make_epochs(make_raw(eo_uv, 2 * i + 1))[0])} for i in range(n)]


def test_difference_has_expected_sign_and_size():
    # Doubling the amplitude raises alpha power by about 6 dB.
    summary = oa.summarize(make_records(10, 5), {})
    assert summary["paired_difference_EC_minus_EO"]["alpha_db"]["mean"] == pytest.approx(6, abs=0.5)
    assert summary["participants_with_higher_alpha_EC"]["alpha_db"] == 3


def test_difference_is_reported_when_reversed():
    summary = oa.summarize(make_records(5, 10), {})
    assert summary["paired_difference_EC_minus_EO"]["alpha_db"]["mean"] == pytest.approx(-6, abs=0.5)
    assert summary["participants_with_higher_alpha_EC"]["alpha_db"] == 0


def test_end_to_end_output_has_no_identifiers(tmp_path, monkeypatch, capsys):
    for i in (1, 2, 3):
        for c in ("EC", "EO"):
            for ext in ("set", "fdt"):
                (tmp_path / f"sub-99990{i}_{c}.{ext}").touch()
    (tmp_path / "sub-999904_EC.set").touch()  # incomplete recording must be ignored
    monkeypatch.setattr(oa.mne.io, "read_raw_eeglab",
                        lambda path, **kw: make_raw(10 if "_EC" in Path(path).name else 4, seed=1))
    out = tmp_path / "out"
    oa.main(["--data-dir", str(tmp_path), "--out-dir", str(out), "--participants", "3"])
    assert {p.name for p in out.iterdir()} == {"group_summary.json", "occipital_psd.png", "spectral_model.png"}
    text = (out / "group_summary.json").read_text(encoding="utf-8")
    assert json.loads(text)["n_participants"] == 3
    assert "sub-" not in text + capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        oa.main(["--data-dir", str(tmp_path), "--participants", "4"])
