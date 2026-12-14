"""Eyes-closed vs eyes-open occipital alpha power in preprocessed MPI-LEMON EEG.

Exploratory, descriptive analysis of a small number of recordings.
Only group-level summaries are printed or saved; no participant-level output.

Usage:
    python occipital_alpha.py --data-dir PATH_TO_SET_AND_FDT_FILES
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

with warnings.catch_warnings(record=True):  # fooof announces its successor, specparam
    from fooof import FOOOF

CONDITIONS = {"EC": "Eyes closed", "EO": "Eyes open"}
CHANNELS = ("O1", "Oz", "O2")
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
EPOCH_SECONDS = 4.0
PSD_RANGE = (1.0, 40.0)
FIT_RANGE = (2.0, 40.0)
MIN_EPOCHS = 30
COLORS = {"EC": "#2a78d6", "EO": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def find_recordings(data_dir: Path, n: int) -> list[dict[str, Path]]:
    """Return the first n participants (sorted by file name) with complete EC and EO pairs."""
    complete = []
    for ec in sorted(data_dir.glob("sub-*_EC.set")):
        eo = ec.with_name(ec.name.replace("_EC.set", "_EO.set"))
        if eo.is_file() and all(p.with_suffix(".fdt").is_file() for p in (ec, eo)):
            complete.append({"EC": ec, "EO": eo})
    if len(complete) < n:
        raise FileNotFoundError(
            f"Found {len(complete)} complete EC/EO recordings in the data folder; {n} are needed."
        )
    return complete[:n]


def make_epochs(raw: mne.io.BaseRaw) -> tuple[mne.Epochs, int]:
    """Cut 4 s non-overlapping epochs and drop those that span a data discontinuity."""
    lookup = {name.lower(): name for name in raw.ch_names}
    missing = [ch for ch in CHANNELS if ch.lower() not in lookup]
    if missing:
        raise ValueError(f"Missing occipital channels: {missing}")
    picks = [lookup[ch.lower()] for ch in CHANNELS]
    sfreq = raw.info["sfreq"]

    boundaries = [
        onset for onset, text in zip(raw.annotations.onset, raw.annotations.description)
        if text.strip().lower() == "boundary"
    ]
    if boundaries:
        raw.set_annotations(raw.annotations + mne.Annotations(
            boundaries, [1.0 / sfreq] * len(boundaries), ["BAD_boundary"] * len(boundaries),
            orig_time=raw.annotations.orig_time,
        ))
    events = mne.make_fixed_length_events(raw, duration=EPOCH_SECONDS)
    epochs = mne.Epochs(
        raw, events, tmin=0, tmax=EPOCH_SECONDS - 1.0 / sfreq, picks=picks,
        baseline=None, reject_by_annotation=True, preload=True, verbose="ERROR",
    )
    if len(epochs) < MIN_EPOCHS:
        raise ValueError(f"Only {len(epochs)} usable epochs (minimum {MIN_EPOCHS})")
    return epochs, len(events)


def occipital_psd(epochs: mne.Epochs) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD in uV^2/Hz, averaged over epochs and occipital channels."""
    n_fft = int(round(EPOCH_SECONDS * epochs.info["sfreq"]))
    spectrum = epochs.compute_psd(
        method="welch", fmin=PSD_RANGE[0], fmax=PSD_RANGE[1],
        n_fft=n_fft, n_per_seg=n_fft, n_overlap=0, window="hann", verbose="ERROR",
    )
    return spectrum.freqs, spectrum.get_data().mean(axis=(0, 1)) * 1e12


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Trapezoidal integral of the PSD from low to high, both ends included (uV^2)."""
    mask = (freqs >= low) & (freqs <= high)
    if mask.sum() < 2:
        raise ValueError(f"Too few frequency bins between {low} and {high} Hz")
    return float(np.trapezoid(psd[mask], freqs[mask]))


def fit_spectrum(freqs: np.ndarray, psd: np.ndarray) -> FOOOF:
    """Separate periodic peaks from the 1/f-like background (fixed mode)."""
    model = FOOOF(peak_width_limits=(1.0, 8.0), max_n_peaks=6, min_peak_height=0.05,
                  peak_threshold=2.0, aperiodic_mode="fixed", verbose=False)
    model.fit(freqs, psd, list(FIT_RANGE))
    if not model.has_model:
        raise RuntimeError("Spectral model did not converge")
    return model


def alpha_peak(model: FOOOF) -> tuple[float, float]:
    """Frequency and height (log10 units above background) of the largest alpha peak."""
    low, high = BANDS["alpha"]
    peaks = [p for p in model.peak_params_ if low <= p[0] <= high]
    if not peaks:
        return math.nan, math.nan
    best = max(peaks, key=lambda p: p[1])
    return float(best[0]), float(best[1])


def measure(epochs: mne.Epochs) -> dict:
    """All spectral measures for one recording (held in memory only)."""
    freqs, psd = occipital_psd(epochs)
    total = band_power(freqs, psd, *PSD_RANGE)
    model = fit_spectrum(freqs, psd)
    frequency, height = alpha_peak(model)
    out = {"freqs": freqs, "psd": psd, "fit_r2": float(model.r_squared_),
           "peak_frequency": frequency, "peak_height": height}
    for band, limits in BANDS.items():
        power = band_power(freqs, psd, *limits)
        out[f"{band}_db"] = 10 * math.log10(power)
        out[f"{band}_relative"] = 100 * power / total
    return out


def describe(values) -> dict:
    """Mean and sample SD over participants, ignoring undefined values."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    return {"mean": round(float(x.mean()), 3) if len(x) else None,
            "sd": round(float(x.std(ddof=1)), 3) if len(x) > 1 else None, "n": len(x)}


def summarize(records: list[dict[str, dict]], epoch_counts: dict) -> dict:
    """Group-level summary. Contains no identifiers and no individual values."""
    keys = [f"{b}_db" for b in BANDS] + [f"{b}_relative" for b in BANDS]
    keys += ["peak_frequency", "peak_height", "fit_r2"]
    summary = {
        "n_participants": len(records),
        "channels": list(CHANNELS),
        "epochs": epoch_counts,
        "conditions": {c: {k: describe([r[c][k] for r in records]) for k in keys}
                       for c in CONDITIONS},
        "paired_difference_EC_minus_EO": {
            k: describe([r["EC"][k] - r["EO"][k] for r in records]) for k in keys if k != "fit_r2"},
    }
    summary["participants_with_higher_alpha_EC"] = {
        k: sum(r["EC"][k] > r["EO"][k] for r in records) for k in ("alpha_db", "alpha_relative")}
    return summary


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel("Frequency (Hz)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlim(*PSD_RANGE)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_group_psd(records, path: Path) -> None:
    """Group mean spectra, and the mean of the within-participant differences."""
    freqs = records[0]["EC"]["freqs"]
    db = {c: np.array([10 * np.log10(r[c]["psd"]) for r in records]) for c in CONDITIONS}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax in (left, right):
        ax.axvspan(*BANDS["alpha"], color="#f0efec", zorder=0)
    for c, label in CONDITIONS.items():
        mean, sd = db[c].mean(0), db[c].std(0, ddof=1)
        left.fill_between(freqs, mean - sd, mean + sd, color=COLORS[c], alpha=0.15, linewidth=0)
        left.plot(freqs, mean, color=COLORS[c], linewidth=2, label=label)
    _style(left, "Occipital power spectrum", "Power spectral density (dB re 1 µV²/Hz)")
    left.legend(frameon=False, labelcolor=INK)

    diff = db["EC"] - db["EO"]
    mean, sd = diff.mean(0), diff.std(0, ddof=1)
    right.axhline(0, color=MUTED, linewidth=1)
    right.fill_between(freqs, mean - sd, mean + sd, color="#4a3aa7", alpha=0.15, linewidth=0)
    right.plot(freqs, mean, color="#4a3aa7", linewidth=2)
    _style(right, "Eyes closed minus eyes open", "Power difference (dB)")
    for ax in (left, right):
        ax.text(10.5, 0.985, "alpha", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=MUTED)
    fig.text(0.01, 0.01, f"MPI-LEMON, n = {len(records)}. Mean of O1, Oz and O2. Lines: group mean. "
             "Bands: ±1 SD across participants. Descriptive only.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_spectral_model(records, path: Path) -> None:
    """FOOOF fit to the group-average spectrum of each condition."""
    freqs = records[0]["EC"]["freqs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (c, label) in zip(axes, CONDITIONS.items()):
        mean = 10 ** np.mean([np.log10(r[c]["psd"]) for r in records], axis=0)
        model = fit_spectrum(freqs, mean)
        background = model.get_params("aperiodic_params")
        line = background[0] - background[1] * np.log10(model.freqs)
        ax.plot(model.freqs, 10 * model.power_spectrum, color=COLORS[c], linewidth=2, label="Group mean")
        ax.plot(model.freqs, 10 * model.fooofed_spectrum_, color=INK, linewidth=1.2, label="Full model fit")
        ax.plot(model.freqs, 10 * line, color=MUTED, linewidth=1.2, linestyle="--",
                label="Aperiodic background")
        _style(ax, f"{label} (model R² = {model.r_squared_:.3f})", "Power spectral density (dB re 1 µV²/Hz)")
        ax.legend(frameon=False, labelcolor=INK)
        ax.yaxis.set_tick_params(labelleft=True)
    fig.text(0.01, 0.01, f"MPI-LEMON, n = {len(records)}. Mean of O1, Oz and O2. "
             f"Fit range {FIT_RANGE[0]:.0f}–{FIT_RANGE[1]:.0f} Hz.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="folder with .set and .fdt files")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--participants", type=int, default=5)
    args = parser.parse_args(argv)
    if args.participants < 2:
        parser.error("--participants must be at least 2, because only group summaries are produced")

    records = []
    counts = {c: {"candidate": 0, "retained": 0} for c in CONDITIONS}
    for number, files in enumerate(find_recordings(args.data_dir, args.participants), start=1):
        record = {}
        for condition, path in files.items():
            raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
            epochs, candidates = make_epochs(raw)
            counts[condition]["candidate"] += candidates
            counts[condition]["retained"] += len(epochs)
            record[condition] = measure(epochs)
        records.append(record)
        print(f"Processed {number}/{args.participants}", flush=True)

    summary = summarize(records, counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "group_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_group_psd(records, args.out_dir / "occipital_psd.png")
    plot_spectral_model(records, args.out_dir / "spectral_model.png")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
