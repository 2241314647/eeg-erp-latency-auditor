from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"subject", "condition", "channel", "time_ms", "voltage_uv"}


def simulate_erp(
    subjects: int = 18,
    conditions: tuple[str, ...] = ("target", "standard"),
    channels: tuple[str, ...] = ("Cz", "Pz"),
    seed: int = 7,
) -> pd.DataFrame:
    """Create a small event-locked ERP dataset with a few intentional outliers."""
    rng = np.random.default_rng(seed)
    time_ms = np.arange(-200, 801, 4)
    rows: list[dict[str, object]] = []

    for subject_idx in range(1, subjects + 1):
        subject = f"S{subject_idx:02d}"
        subject_latency_shift = rng.normal(0, 18)
        if subject_idx in {5, 14}:
            subject_latency_shift += 95

        for condition in conditions:
            for channel in channels:
                peak_center = 330 if condition == "target" else 245
                peak_center += 12 if channel == "Pz" else 0
                peak_center += subject_latency_shift

                amplitude = 8.5 if condition == "target" else 4.8
                amplitude += 1.0 if channel == "Pz" else 0
                if subject_idx == 11 and condition == "target":
                    amplitude *= 0.25

                baseline = rng.normal(0, 0.25)
                noise = rng.normal(0, 0.55, size=time_ms.size)
                waveform = baseline + noise
                waveform += amplitude * np.exp(-0.5 * ((time_ms - peak_center) / 54) ** 2)
                waveform -= 2.2 * np.exp(-0.5 * ((time_ms - 120) / 35) ** 2)

                for t, voltage in zip(time_ms, waveform):
                    rows.append(
                        {
                            "subject": subject,
                            "condition": condition,
                            "channel": channel,
                            "time_ms": int(t),
                            "voltage_uv": float(voltage),
                        }
                    )

    return pd.DataFrame(rows)


def robust_z(values: pd.Series) -> pd.Series:
    median = values.median()
    mad = (values - median).abs().median()
    if mad == 0 or np.isnan(mad):
        return pd.Series(np.zeros(len(values)), index=values.index)
    return 0.6745 * (values - median) / mad


def find_peaks(
    df: pd.DataFrame,
    window: tuple[float, float],
    peak: str,
    min_abs_amplitude: float,
) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    windowed = df[(df["time_ms"] >= window[0]) & (df["time_ms"] <= window[1])].copy()
    if windowed.empty:
        raise ValueError("No samples found inside the requested latency window.")

    records: list[dict[str, object]] = []
    group_cols = ["subject", "condition", "channel"]
    for (subject, condition, channel), group in windowed.groupby(group_cols, sort=True):
        if peak == "negative":
            idx = group["voltage_uv"].idxmin()
        else:
            idx = group["voltage_uv"].idxmax()
        row = group.loc[idx]
        records.append(
            {
                "subject": subject,
                "condition": condition,
                "channel": channel,
                "peak_time_ms": float(row["time_ms"]),
                "peak_voltage_uv": float(row["voltage_uv"]),
                "abs_peak_voltage_uv": abs(float(row["voltage_uv"])),
                "low_amplitude": abs(float(row["voltage_uv"])) < min_abs_amplitude,
            }
        )

    peaks = pd.DataFrame(records)
    peaks["latency_robust_z"] = peaks.groupby(["condition", "channel"])["peak_time_ms"].transform(robust_z)
    peaks["amplitude_robust_z"] = peaks.groupby(["condition", "channel"])["abs_peak_voltage_uv"].transform(robust_z)
    peaks["latency_outlier"] = peaks["latency_robust_z"].abs() > 3.5
    peaks["amplitude_outlier"] = peaks["amplitude_robust_z"].abs() > 3.5
    peaks["needs_review"] = peaks[["low_amplitude", "latency_outlier", "amplitude_outlier"]].any(axis=1)
    return peaks.sort_values(["needs_review", "condition", "channel", "subject"], ascending=[False, True, True, True])


def summarize(peaks: pd.DataFrame) -> dict[str, object]:
    grouped = peaks.groupby(["condition", "channel"])
    summary_rows = []
    for (condition, channel), group in grouped:
        summary_rows.append(
            {
                "condition": condition,
                "channel": channel,
                "n_subjects": int(group["subject"].nunique()),
                "median_peak_time_ms": round(float(group["peak_time_ms"].median()), 2),
                "median_abs_peak_voltage_uv": round(float(group["abs_peak_voltage_uv"].median()), 3),
                "review_count": int(group["needs_review"].sum()),
            }
        )
    return {
        "total_peak_rows": int(len(peaks)),
        "rows_needing_review": int(peaks["needs_review"].sum()),
        "groups": summary_rows,
    }


def plot_waveforms(df: pd.DataFrame, peaks: pd.DataFrame, out_path: Path) -> None:
    grand = (
        df.groupby(["condition", "channel", "time_ms"], as_index=False)["voltage_uv"]
        .mean()
        .sort_values("time_ms")
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    channels = list(grand["channel"].drop_duplicates())[:2]
    if len(channels) == 1:
        axes = [axes[0]]

    for ax, channel in zip(axes, channels):
        channel_data = grand[grand["channel"] == channel]
        for condition, condition_data in channel_data.groupby("condition"):
            ax.plot(condition_data["time_ms"], condition_data["voltage_uv"], label=condition)
            median_peak = peaks[(peaks["channel"] == channel) & (peaks["condition"] == condition)][
                "peak_time_ms"
            ].median()
            ax.axvline(median_peak, linestyle="--", alpha=0.35)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.4)
        ax.set_title(channel)
        ax.set_xlabel("Time (ms)")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Voltage (uV)")
    axes[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit ERP peak latency and amplitude consistency.")
    parser.add_argument("--input", type=Path, help="Long-format ERP CSV to audit.")
    parser.add_argument("--simulate", action="store_true", help="Generate a simulated ERP CSV before auditing.")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--window", type=float, nargs=2, default=(250, 500), metavar=("START_MS", "END_MS"))
    parser.add_argument("--peak", choices=("positive", "negative"), default="positive")
    parser.add_argument("--min-abs-amplitude", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.simulate:
        df = simulate_erp()
        input_path = args.out / "simulated_erp.csv"
        df.to_csv(input_path, index=False)
    elif args.input:
        input_path = args.input
        df = pd.read_csv(input_path)
    else:
        raise SystemExit("Provide --simulate or --input path/to/erp.csv")

    peaks = find_peaks(df, tuple(args.window), args.peak, args.min_abs_amplitude)
    report_path = args.out / "erp_peak_report.csv"
    summary_path = args.out / "erp_peak_summary.json"
    plot_path = args.out / "erp_waveforms.png"

    peaks.to_csv(report_path, index=False)
    summary = summarize(peaks)
    summary["input"] = str(input_path)
    summary["latency_window_ms"] = [float(args.window[0]), float(args.window[1])]
    summary["peak_polarity"] = args.peak
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_waveforms(df, peaks, plot_path)

    print(f"Audited {summary['total_peak_rows']} subject/condition/channel peaks")
    print(f"Rows needing review: {summary['rows_needing_review']}")
    print(f"Wrote: {report_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {plot_path}")


if __name__ == "__main__":
    main()
