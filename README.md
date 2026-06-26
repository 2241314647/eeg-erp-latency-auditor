# EEG ERP Latency Auditor

A compact Python utility for checking whether event-related potential (ERP)
peaks are plausible and consistent across subjects, channels, and conditions.

The demo generates simulated event-locked EEG waveforms, detects positive or
negative peaks inside a latency window, summarizes peak latency/amplitude, and
flags likely outliers. It is intended as a lightweight research QA companion
before downstream EEG/BCI modeling or statistics.

## What it checks

- Per-subject peak latency and amplitude in a configurable time window.
- Condition-level robust outliers using median absolute deviation (MAD).
- Missing or low-amplitude peaks.
- A compact visual overlay of grand-average waveforms and detected peaks.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the demo

```bash
python -m eeg_erp_latency_auditor --simulate --out outputs
```

Expected outputs:

- `outputs/simulated_erp.csv`
- `outputs/erp_peak_report.csv`
- `outputs/erp_peak_summary.json`
- `outputs/erp_waveforms.png`

## Use your own CSV

Input data should be in long format:

| column | description |
| --- | --- |
| `subject` | subject/session identifier |
| `condition` | event or stimulus condition |
| `channel` | EEG channel name |
| `time_ms` | event-relative time in milliseconds |
| `voltage_uv` | ERP amplitude in microvolts |

Example:

```bash
python -m eeg_erp_latency_auditor --input my_erp.csv --out outputs --peak positive --window 250 500
```

## Notes

This is not a replacement for full ERP statistics or source-level analysis.
It is a quick quality screen to catch timing shifts, weak peaks, and subjects
that deserve manual review.
