# Resting-State EEG: A Small Exploratory Analysis

**This is not an independent research study.** It is a small, descriptive look at a well-known effect, kept here to show the analysis steps.

A reproducible analysis of **real human EEG** from the public MPI-LEMON dataset. It compares occipital alpha power (8–13 Hz) between eyes-closed and eyes-open rest, using Python and MNE.

> **Scope.** This is an exploratory, descriptive exercise with five participants. It includes no significance tests and supports no population-level or clinical conclusions. Only group-level summaries are published here.

![Group mean occipital spectra for eyes-closed and eyes-open rest, and their difference](results/occipital_psd.png)

## Results

Values are mean ± SD across five participants, using the average of O1, Oz and O2.

| Measure | Eyes closed | Eyes open | Paired difference (closed − open) |
|---|---:|---:|---:|
| Alpha power (dB re 1 µV²) | 18.12 ± 3.75 | 12.32 ± 3.30 | 5.79 ± 2.00 |
| Relative alpha power (% of 1–40 Hz) | 43.7 ± 8.0 | 24.9 ± 6.2 | 18.8 ± 7.7 points |
| Alpha peak height above background (log10 units) | 1.26 ± 0.22 | 0.62 ± 0.18 | 0.64 ± 0.21 |
| Alpha peak frequency (Hz) | 9.85 ± 0.73 | 10.07 ± 0.54 | −0.21 ± 0.68 |

- Alpha power was higher with eyes closed in all five participants, in both absolute and relative terms.
- The difference was not limited to alpha. Theta (4–8 Hz) was 3.57 ± 2.95 dB higher and beta (13–30 Hz) 1.40 ± 0.75 dB higher with eyes closed. The group mean difference was largest near 10 Hz.

The direction agrees with the well-known increase in posterior alpha activity when the eyes are closed. This analysis demonstrates a working pipeline, not a new finding. All values are in [`results/group_summary.json`](results/group_summary.json).

## Data

**Source.** MPI-LEMON (Leipzig Study for Mind-Body-Emotion Interactions), preprocessed resting-state EEG. The recording session had sixteen 60-second blocks, eight per condition.

**Preprocessing by the dataset authors.** Downsampling to 250 Hz, 1–45 Hz band-pass filtering, removal of poor channels and data segments, and ICA-based removal of eye and heartbeat artifacts. I did not repeat or audit these steps.

**Participants used.** The first five participants, in file-name order, with complete recordings for both conditions. They were not selected by their results.

**Terms of use.** The [NITRC dataset page](https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html) lists the Public Domain Dedication and License (PDDL). The data descriptor asks users to agree to the data usage terms, which prohibit identifying individuals. **No EEG recordings or participant-level results are included in this repository.** Please obtain the data from the official source and follow its terms.

**Citation.** If you use the data, cite:

> Babayan, A., Erbey, M., Kumral, D., et al. (2019). A mind-brain-body dataset of MRI, EEG, cognition, emotion, and peripheral physiology in young and old adults. *Scientific Data, 6*, 180308. https://doi.org/10.1038/sdata.2018.308

## Method

1. **Epochs.** Each recording is cut into 4-second, non-overlapping epochs. Epochs that span a discontinuity marker are dropped. Across participants, 544 of 593 eyes-closed and 533 of 585 eyes-open epochs were kept.
2. **Power spectrum.** Welch's method with a 4-second Hann window (0.25 Hz resolution), averaged over epochs and over O1, Oz and O2.
3. **Band power.** Trapezoidal integration of the spectrum (µV²/Hz) over theta, alpha and beta bands gives absolute power *P* in µV².
   - *Decibels:* 10 · log₁₀(*P* / 1 µV²), computed for each participant before averaging. The paired difference is therefore 10 · log₁₀(*P*closed / *P*open), and the mean of 5.79 dB corresponds to about 3.8 times higher alpha power (geometric mean ratio).
   - *Relative power:* 100 × band power / total 1–40 Hz power, using absolute µV² values rather than decibels. Differences are in percentage points.
4. **Spectral model.** [FOOOF](https://fooof-tools.github.io/fooof/) separates peaks from the 1/f-like background over 2–40 Hz. The largest peak between 8 and 13 Hz is reported.
5. **Summary.** Measures are computed per participant in memory, then only means, SDs and counts are saved.

![Spectral model fitted to the group mean spectrum of each condition](results/spectral_model.png)

## Run

Tested with Python 3.12 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the `.set` and `.fdt` files for both conditions (`EC` and `EO`) of `sub-010002` to `sub-010006` from the [official server](https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/) into one folder, then run:

```bash
python occipital_alpha.py --data-dir path/to/eeg
```

This recreates the files in `results/`. The tests use synthetic signals and need no download:

```bash
python -m pytest
```

The tests cover band-power integration, recovery of a known sine-wave power, boundary rejection, error handling, alpha-peak detection, and the absence of participant identifiers in the output.

## Limitations

- **Five participants.** The sample is too small to generalize, and the SDs are imprecise.
- **No inferential statistics.** The results describe these recordings only.
- **Reference and sensor level.** Data were recorded against FCz and analyzed as distributed, without re-referencing. Scalp power depends on the reference and does not identify cortical sources.
- **No additional artifact review** beyond the dataset authors' preprocessing.
- **Separate artifact removal.** The dataset authors cleaned the two conditions separately, so part of the difference could reflect preprocessing.
- **Spectral model fit.** The fitted background departs from the spectrum below about 4 Hz and above about 34 Hz, probably in part because of the 1–45 Hz filter. Peak heights are therefore approximate, and background parameters are not reported. Mean R² was 0.98 in both conditions, which does not rule out such local misfit.
- **Fixed alpha band.** A single 8–13 Hz band may not suit every participant.

## Use of AI tools

The code, tests and documentation were developed with substantial assistance from an AI coding tool (Claude). The band-power result was checked with a separate SciPy calculation that reads the data files directly (alpha difference 5.80 ± 2.00 dB).

## Reference

- Donoghue, T., Haller, M., Peterson, E. J., et al. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience, 23*, 1655–1665. https://doi.org/10.1038/s41593-020-00744-x
