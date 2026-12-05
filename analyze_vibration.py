"""Reproducible analysis for the ESP32-C3 / MPU6050 fan vibration project.

Run from any working directory:
    python analysis/complete_vibration_analysis.py

The script reads the four original CSVs under data/raw, preserves them,
creates analysis-only interpolated channels for flagged identical-axis rows,
and writes tables/figures to results/ and data/processed/.
"""
from __future__ import annotations

from pathlib import Path
from fractions import Fraction
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch, resample_poly
from scipy.stats import skew, kurtosis

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
for folder in (PROC_DIR, RESULTS_DIR, FIG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

FILES = {
    "Motor_OFF": "Motor_OFF.csv",
    "Healthy_100": "Healthy_100.csv",
    "Healthy_80": "Healthy_80.csv",
    "Faulty_100": "Faulty_100.csv",
}
CONDITIONS = list(FILES)
AXIS_COLS = ["Accel_X", "Accel_Y", "Accel_Z"]
AXIS_LABELS = ["X", "Y", "Z"]
AXIS_UNITS = "m/s²"
STARTUP_TRIM_S = 2.0
SEGMENT_SECONDS = 5.12
FFT_LENGTHS = [256, 512, 1024]
WINDOWS = {"Hann": np.hanning, "Rectangular": lambda n: np.ones(n)}
SAMPLING_RATES = [100, 50, 25]
RANDOM_STATE = 42


def find_column(columns, candidates):
    normalized = {
        col: "".join(ch.lower() for ch in str(col) if ch.isalnum())
        for col in columns
    }
    for candidate in candidates:
        target = "".join(ch.lower() for ch in candidate if ch.isalnum())
        for original, value in normalized.items():
            if value == target:
                return original
    raise ValueError(
        f"Required column not found. Tried {candidates}; available: {list(columns)}"
    )


def load_and_prepare():
    loaded = {}
    processed_frames = []
    quality_rows = []
    overall_rows = []
    fft_peak_rows = []

    for condition, filename in FILES.items():
        path = RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing required raw recording: {path}")

        raw = pd.read_csv(path)
        time_col = find_column(raw.columns, ["Time_ms", "Time_s", "Time"])
        x_col = find_column(raw.columns, ["Accel_X", "Accel_X_m_s2", "Acceleration_X"])
        y_col = find_column(raw.columns, ["Accel_Y", "Accel_Y_m_s2", "Acceleration_Y"])
        z_col = find_column(raw.columns, ["Accel_Z", "Accel_Z_m_s2", "Acceleration_Z"])

        numeric = pd.DataFrame({
            "Time_original": pd.to_numeric(raw[time_col], errors="coerce"),
            "Accel_X": pd.to_numeric(raw[x_col], errors="coerce"),
            "Accel_Y": pd.to_numeric(raw[y_col], errors="coerce"),
            "Accel_Z": pd.to_numeric(raw[z_col], errors="coerce"),
        })
        if "Speed_percent" in raw.columns:
            numeric["Speed_percent"] = pd.to_numeric(raw["Speed_percent"], errors="coerce")
        else:
            speed_map = {"Motor_OFF": 0, "Healthy_80": 80, "Healthy_100": 100, "Faulty_100": 100}
            numeric["Speed_percent"] = speed_map[condition]

        numeric = numeric.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["Time_original", *AXIS_COLS]
        )
        numeric = numeric.sort_values("Time_original").drop_duplicates("Time_original").reset_index(drop=True)

        # Raw logger timestamps are milliseconds (Time_ms). For Time_s columns, retain seconds.
        if "ms" in str(time_col).lower():
            time_seconds = numeric["Time_original"].to_numpy(dtype=float) / 1000.0
        else:
            time_seconds = numeric["Time_original"].to_numpy(dtype=float)
            # Handle a generic Time column that is actually milliseconds.
            if len(time_seconds) > 1 and np.median(np.diff(time_seconds)) > 1:
                time_seconds = time_seconds / 1000.0

        time_seconds = time_seconds - time_seconds[0]
        raw_fs = 1.0 / np.median(np.diff(time_seconds))

        # Flag rows where all three axes have exactly the same recorded value.
        values = numeric[AXIS_COLS].to_numpy(dtype=float)
        suspicious_all = (
            np.isclose(values[:, 0], values[:, 1], atol=1e-7, rtol=0)
            & np.isclose(values[:, 1], values[:, 2], atol=1e-7, rtol=0)
        )

        keep = time_seconds >= STARTUP_TRIM_S
        trimmed = numeric.loc[keep].copy().reset_index(drop=True)
        trimmed_time = time_seconds[keep] - STARTUP_TRIM_S
        suspicious = suspicious_all[keep]

        # Keep original values unchanged in Accel_*; interpolate only analysis columns.
        df = pd.DataFrame({
            "Time_ms": trimmed["Time_original"].to_numpy(),
            "Time_s": trimmed_time,
            "Speed_percent": trimmed["Speed_percent"].to_numpy(),
            "Accel_X": trimmed["Accel_X"].to_numpy(),
            "Accel_Y": trimmed["Accel_Y"].to_numpy(),
            "Accel_Z": trimmed["Accel_Z"].to_numpy(),
            "Condition": condition,
            "Data_Quality_Flag": np.where(suspicious, "SUSPECT_IDENTICAL_AXES", "OK"),
        })

        analysis = {}
        for axis in AXIS_COLS:
            s = df[axis].astype(float).copy()
            s.loc[suspicious] = np.nan
            s = s.interpolate(method="linear", limit_direction="both")
            if s.isna().any():
                raise ValueError(f"Unresolved missing values in {condition}/{axis}")
            centered = s.to_numpy(dtype=float) - float(s.mean())
            df[f"{axis}_analysis"] = s.to_numpy(dtype=float)
            df[f"{axis}_centered"] = centered
            analysis[axis] = centered

        fs = 1.0 / np.median(np.diff(df["Time_s"].to_numpy(dtype=float)))
        duration = float(df["Time_s"].iloc[-1]) if len(df) else 0.0
        quality_rows.append({
            "Condition": condition,
            "Original_Samples": len(raw),
            "Valid_Samples": len(numeric),
            "Samples_After_2s_Trim": len(df),
            "Original_Duration_s": float(time_seconds[-1]),
            "Analysis_Duration_s": duration,
            "Sampling_Rate_Hz": fs,
            "Flagged_Identical_Axis_Rows_Original": int(suspicious_all.sum()),
            "Flagged_Identical_Axis_Rows_After_Trim": int(suspicious.sum()),
        })

        arr = np.column_stack([analysis[a] for a in AXIS_COLS])
        row = {"Condition": condition, "Sampling_Rate_Hz": fs, "Samples": len(df)}
        for axis, col in zip(AXIS_LABELS, AXIS_COLS):
            sig = analysis[col]
            rms = float(np.sqrt(np.mean(sig ** 2)))
            peak = float(np.max(np.abs(sig)))
            row[f"RMS_{axis}_m_s2"] = rms
            row[f"STD_{axis}_m_s2"] = float(np.std(sig))
            row[f"PeakToPeak_{axis}_m_s2"] = float(np.ptp(sig))
            row[f"PeakAbs_{axis}_m_s2"] = peak
            row[f"CrestFactor_{axis}"] = peak / rms if rms else 0.0

            n = len(sig)
            win = np.hanning(n)
            spectrum = np.abs(np.fft.rfft(sig * win)) * (2.0 / np.sum(win))
            freqs = np.fft.rfftfreq(n, d=1.0 / fs)
            if len(spectrum) > 1:
                spectrum[0] = 0
                peak_idx = int(np.argmax(spectrum[1:]) + 1)
            else:
                peak_idx = 0
            fft_peak_rows.append({
                "Condition": condition,
                "Axis": axis,
                "Dominant_Frequency_Hz": float(freqs[peak_idx]),
                "Dominant_Amplitude_m_s2": float(spectrum[peak_idx]),
                "Frequency_Resolution_Hz": float(fs / n),
                "Nyquist_Frequency_Hz": float(fs / 2),
            })

        row["Overall_RMS_3axis_m_s2"] = float(np.sqrt(np.mean(arr ** 2)))
        overall_rows.append(row)

        # Enrich saved processed data with analysis-only columns.
        processed_frames.append(df)
        loaded[condition] = {
            "df": df,
            "time": df["Time_s"].to_numpy(dtype=float),
            "signals": arr,
            "fs": float(fs),
            "duration": duration,
        }

    processed = pd.concat(processed_frames, ignore_index=True)
    processed.to_csv(PROC_DIR / "all_conditions_processed.csv", index=False)

    quality_df = pd.DataFrame(quality_rows)
    overall_df = pd.DataFrame(overall_rows)
    peaks_df = pd.DataFrame(fft_peak_rows)
    quality_df.to_csv(RESULTS_DIR / "data_quality_summary.csv", index=False)
    overall_df.to_csv(RESULTS_DIR / "vibration_features.csv", index=False)
    peaks_df.to_csv(RESULTS_DIR / "fft_dominant_peaks.csv", index=False)
    return loaded, quality_df, overall_df, peaks_df


def make_segments(signals, fs, seconds=SEGMENT_SECONDS, overlap=0.0):
    n = int(round(seconds * fs))
    step = max(1, int(round(n * (1.0 - overlap))))
    out = []
    for start in range(0, len(signals) - n + 1, step):
        out.append((start, signals[start:start + n]))
    return out


def extract_segment_features(segment, fs, window_name="Hann"):
    feature = {}
    for i, axis in enumerate(AXIS_LABELS):
        sig = np.asarray(segment[:, i], dtype=float)
        sig = sig - np.mean(sig)
        rms = float(np.sqrt(np.mean(sig ** 2)))
        peak = float(np.max(np.abs(sig)))
        feature[f"{axis}_RMS"] = rms
        feature[f"{axis}_STD"] = float(np.std(sig))
        feature[f"{axis}_Peak"] = peak
        feature[f"{axis}_PeakToPeak"] = float(np.ptp(sig))
        feature[f"{axis}_CrestFactor"] = peak / rms if rms > 0 else 0.0
        feature[f"{axis}_Skewness"] = float(skew(sig, bias=False)) if len(sig) > 2 else 0.0
        feature[f"{axis}_Kurtosis"] = float(kurtosis(sig, fisher=True, bias=False)) if len(sig) > 3 else 0.0

        win = WINDOWS[window_name](len(sig))
        spec = np.abs(np.fft.rfft(sig * win))
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        if len(spec):
            spec[0] = 0
        power = spec ** 2
        total = float(np.sum(power))
        if total > 0:
            idx = int(np.argmax(spec))
            feature[f"{axis}_DominantFrequency_Hz"] = float(freqs[idx])
            feature[f"{axis}_SpectralCentroid_Hz"] = float(np.sum(freqs * spec) / np.sum(spec))
            feature[f"{axis}_SpectralBandwidth_Hz"] = float(
                np.sqrt(np.sum(((freqs - feature[f"{axis}_SpectralCentroid_Hz"]) ** 2) * spec) / np.sum(spec))
            )
        else:
            feature[f"{axis}_DominantFrequency_Hz"] = 0.0
            feature[f"{axis}_SpectralCentroid_Hz"] = 0.0
            feature[f"{axis}_SpectralBandwidth_Hz"] = 0.0

        bands = [(0, 5), (5, 10), (10, 20), (20, fs / 2 + 1e-9)]
        for low, high in bands:
            mask = (freqs >= low) & (freqs < high)
            rel = float(np.sum(power[mask]) / total) if total > 0 else 0.0
            feature[f"{axis}_RelativePower_{low:g}_{high:g}Hz"] = rel

    feature["Combined_RMS"] = float(np.sqrt(np.mean(np.asarray(segment, dtype=float) ** 2)))
    return feature


def segment_feature_table(loaded, overlap=0.0):
    rows = []
    for condition in CONDITIONS:
        rec = loaded[condition]
        segments = make_segments(rec["signals"], rec["fs"], overlap=overlap)
        for seg_id, (start, segment) in enumerate(segments):
            features = extract_segment_features(segment, rec["fs"], "Hann")
            features.update({
                "Condition": condition,
                "Segment": seg_id,
                "Start_Time_s": float(rec["time"][start]),
                "End_Time_s": float(rec["time"][start + len(segment) - 1]),
                "Sampling_Rate_Hz": rec["fs"],
            })
            rows.append(features)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "segment_features.csv", index=False)
    return df


def save_time_and_frequency_figures(loaded, overall_df):
    # Time-domain plot: first 10 seconds, all axes, one panel per condition.
    fig, axs = plt.subplots(4, 1, figsize=(13, 11), sharex=False)
    for ax, condition in zip(axs, CONDITIONS):
        rec = loaded[condition]
        mask = rec["time"] <= 10
        for i, label in enumerate(AXIS_LABELS):
            ax.plot(rec["time"][mask], rec["signals"][mask, i], label=label, linewidth=0.75)
        ax.set_title(condition)
        ax.set_ylabel(f"Acceleration ({AXIS_UNITS})")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8)
    axs[-1].set_xlabel("Elapsed time after startup trim (s)")
    fig.suptitle("Time-Domain Vibration Signals (First 10 Seconds)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "time_domain_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Overall RMS.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(overall_df["Condition"], overall_df["Overall_RMS_3axis_m_s2"])
    ax.set_ylabel("Overall 3-axis RMS (m/s²)")
    ax.set_title("Overall Vibration RMS by Operating Condition")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rms_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Per-axis RMS.
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(overall_df))
    width = 0.24
    for j, axis in enumerate(AXIS_LABELS):
        ax.bar(x + (j - 1) * width, overall_df[f"RMS_{axis}_m_s2"], width, label=f"{axis} axis")
    ax.set_xticks(x)
    ax.set_xticklabels(overall_df["Condition"], rotation=15)
    ax.set_ylabel("RMS (m/s²)")
    ax.set_title("Per-Axis Vibration RMS by Operating Condition")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "axis_rms_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # FFT X axis for all conditions.
    fig, ax = plt.subplots(figsize=(11, 5))
    for condition in CONDITIONS:
        rec = loaded[condition]
        sig = rec["signals"][:, 0]
        win = np.hanning(len(sig))
        mag = np.abs(np.fft.rfft(sig * win)) * (2.0 / np.sum(win))
        freq = np.fft.rfftfreq(len(sig), d=1.0 / rec["fs"])
        mag[0] = 0
        ax.plot(freq, mag, label=condition, linewidth=1)
    ax.set_xlim(0, min(50, min(r["fs"] / 2 for r in loaded.values())))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FFT amplitude (m/s²)")
    ax.set_title("X-Axis FFT Comparison (Hann Window)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fft_x_axis_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Welch PSD comparison, healthy vs faulty at 100% command.
    fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, axis_idx, axis in zip(axs, range(3), AXIS_LABELS):
        for condition in ["Healthy_100", "Faulty_100"]:
            rec = loaded[condition]
            sig = rec["signals"][:, axis_idx]
            nperseg = min(1024, len(sig))
            f, pxx = welch(sig, fs=rec["fs"], window="hann", nperseg=nperseg,
                           noverlap=nperseg // 2, detrend="constant", scaling="density")
            ax.semilogy(f, pxx, label=condition)
        ax.set_ylabel(f"{axis} PSD ((m/s²)²/Hz)")
        ax.grid(alpha=0.25)
        ax.legend()
    axs[-1].set_xlim(0, 50)
    axs[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("Welch PSD: Healthy 100% vs Faulty 100%")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "welch_healthy_vs_faulty.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_fft_length_experiment(loaded):
    rows = []
    for condition in CONDITIONS:
        rec = loaded[condition]
        sig = rec["signals"][:, 0]
        fs = rec["fs"]
        for nperseg in FFT_LENGTHS:
            if len(sig) < nperseg:
                continue
            f, pxx = welch(sig, fs=fs, window="hann", nperseg=nperseg,
                           noverlap=nperseg // 2, detrend="constant", scaling="density")
            idx = int(np.argmax(pxx[1:]) + 1)
            rows.append({
                "Condition": condition,
                "Axis": "X",
                "FFT_Length_samples": nperseg,
                "Observation_Window_s": nperseg / fs,
                "Frequency_Resolution_Hz": fs / nperseg,
                "Dominant_PSD_Frequency_Hz": float(f[idx]),
                "Peak_PSD": float(pxx[idx]),
                "Window": "Hann",
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fft_length_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for condition in CONDITIONS:
        sub = df[df["Condition"] == condition]
        ax.plot(sub["FFT_Length_samples"], sub["Dominant_PSD_Frequency_Hz"], marker="o", label=condition)
    ax.set_xticks(FFT_LENGTHS)
    ax.set_xlabel("Welch segment / FFT length (samples)")
    ax.set_ylabel("Dominant PSD frequency (Hz)")
    ax.set_title("Effect of FFT Length on Dominant Frequency Estimate")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fft_length_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return df


def run_windowing_experiment(loaded):
    rows = []
    nfft = 512
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, condition in zip(axs.flat, CONDITIONS):
        rec = loaded[condition]
        sig = rec["signals"][:nfft, 0]
        fs = rec["fs"]
        if len(sig) < nfft:
            continue
        sig = sig - np.mean(sig)
        for window_name, window_fn in WINDOWS.items():
            window = window_fn(nfft)
            spec = np.abs(np.fft.rfft(sig * window)) * (2.0 / np.sum(window))
            freq = np.fft.rfftfreq(nfft, d=1.0 / fs)
            spec[0] = 0
            power = spec ** 2
            peak_idx = int(np.argmax(spec))
            main_lobe = np.zeros_like(power, dtype=bool)
            main_lobe[max(0, peak_idx - 2):min(len(power), peak_idx + 3)] = True
            total_energy = float(np.sum(power))
            leakage_pct = (100.0 * float(np.sum(power[~main_lobe])) / total_energy) if total_energy else 0.0
            rows.append({
                "Condition": condition,
                "Window": window_name,
                "FFT_Length_samples": nfft,
                "Observation_Window_s": nfft / fs,
                "Dominant_Frequency_Hz": float(freq[peak_idx]),
                "Peak_Magnitude_unscaled": float(spec[peak_idx]),
                "Energy_Outside_Peak_pm2_Bins_percent": leakage_pct,
            })
            # Plot normalized spectrum to compare shape, not absolute window gain.
            normalized = spec / np.max(spec) if np.max(spec) else spec
            ax.plot(freq, normalized, label=window_name)
        ax.set_title(condition)
        ax.set_xlim(0, fs / 2)
        ax.set_ylabel("Normalized FFT magnitude")
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in axs[-1, :]:
        ax.set_xlabel("Frequency (Hz)")
    fig.suptitle("Windowing Comparison: Hann vs Rectangular (512 Samples)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fft_windowing_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "fft_window_comparison.csv", index=False)
    return df


def run_sampling_rate_experiment(loaded):
    rows = []
    target_rates = SAMPLING_RATES
    for condition in CONDITIONS:
        rec = loaded[condition]
        original_fs = rec["fs"]
        signals = rec["signals"]
        for target_fs in target_rates:
            if target_fs > original_fs + 0.5:
                continue
            ratio = Fraction(target_fs / original_fs).limit_denominator(10000)
            resampled = resample_poly(signals, ratio.numerator, ratio.denominator, axis=0)
            effective_fs = original_fs * ratio.numerator / ratio.denominator
            for axis_idx, axis in enumerate(AXIS_LABELS):
                sig = resampled[:, axis_idx]
                sig = sig - np.mean(sig)
                rms = float(np.sqrt(np.mean(sig ** 2)))
                f, pxx = welch(sig, fs=effective_fs, window="hann",
                               nperseg=min(512, len(sig)),
                               noverlap=min(256, max(0, min(512, len(sig)) // 2)),
                               detrend="constant", scaling="density")
                idx = int(np.argmax(pxx[1:]) + 1) if len(pxx) > 1 else 0
                rows.append({
                    "Condition": condition,
                    "Target_Sampling_Rate_Hz": target_fs,
                    "Effective_Sampling_Rate_Hz": effective_fs,
                    "Axis": axis,
                    "RMS_m_s2": rms,
                    "Dominant_PSD_Frequency_Hz": float(f[idx]),
                    "Nyquist_Frequency_Hz": effective_fs / 2,
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sampling_rate_comparison.csv", index=False)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, condition in zip(axs.flat, CONDITIONS):
        sub = df[df["Condition"] == condition]
        for axis in AXIS_LABELS:
            axis_data = sub[sub["Axis"] == axis]
            ax.plot(axis_data["Target_Sampling_Rate_Hz"], axis_data["Dominant_PSD_Frequency_Hz"],
                    marker="o", label=axis)
        ax.set_title(condition)
        ax.set_xticks([25, 50, 100])
        ax.set_xlabel("Sampling rate (Hz)")
        ax.set_ylabel("Dominant PSD frequency (Hz)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Effect of Sampling Rate on Dominant Frequency Estimates")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sampling_rate_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return df


def fit_four_class_models(segment_df):
    meta_cols = ["Condition", "Segment", "Start_Time_s", "End_Time_s", "Sampling_Rate_Hz"]
    feature_cols = [c for c in segment_df.columns if c not in meta_cols]
    X_all = segment_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    # Features should be finite; drop a feature only if it has non-finite values.
    X_all = X_all.dropna(axis=1)
    y_all = segment_df["Condition"]

    train_idx, test_idx = [], []
    split_rows = []
    for condition in CONDITIONS:
        indices = segment_df.index[segment_df["Condition"] == condition].tolist()
        split_at = int(np.floor(0.70 * len(indices)))
        # Ensure at least one sample on each side whenever possible.
        if len(indices) >= 2:
            split_at = min(max(split_at, 1), len(indices) - 1)
        train_idx.extend(indices[:split_at])
        test_idx.extend(indices[split_at:])
        split_rows.append({"Condition": condition, "Segments": len(indices),
                           "Train_Segments": split_at, "Test_Segments": len(indices) - split_at})

    X_train, X_test = X_all.loc[train_idx], X_all.loc[test_idx]
    y_train, y_test = y_all.loc[train_idx], y_all.loc[test_idx]
    pd.DataFrame(split_rows).to_csv(RESULTS_DIR / "classification_split_summary.csv", index=False)

    model_specs = {
        "SVM_RBF": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            class_weight="balanced", max_features="sqrt"
        ),
    }

    metric_rows, prediction_rows, report_rows = [], [], []
    labels = CONDITIONS
    for model_name, model in model_specs.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metric_rows.append({
            "Model": model_name,
            "Train_Segments": len(train_idx),
            "Test_Segments": len(test_idx),
            "Accuracy_percent": 100 * accuracy_score(y_test, pred),
            "Balanced_Accuracy_percent": 100 * balanced_accuracy_score(y_test, pred),
            "Macro_Precision_percent": 100 * precision_score(y_test, pred, average="macro", zero_division=0),
            "Macro_Recall_percent": 100 * recall_score(y_test, pred, average="macro", zero_division=0),
            "Macro_F1_percent": 100 * f1_score(y_test, pred, average="macro", zero_division=0),
        })
        report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
        for label in labels:
            if label in report:
                report_rows.append({"Model": model_name, "Class": label,
                                    "Precision": report[label]["precision"],
                                    "Recall": report[label]["recall"],
                                    "F1_score": report[label]["f1-score"],
                                    "Support": report[label]["support"]})
        for idx, truth, prediction in zip(test_idx, y_test, pred):
            r = segment_df.loc[idx]
            prediction_rows.append({
                "Model": model_name,
                "Condition_True": truth,
                "Condition_Predicted": prediction,
                "Segment": int(r["Segment"]),
                "Start_Time_s": float(r["Start_Time_s"]),
                "End_Time_s": float(r["End_Time_s"]),
            })

        cm = confusion_matrix(y_test, pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        cm_df.index.name = "True_Condition"
        cm_df.to_csv(RESULTS_DIR / f"confusion_matrix_{model_name}.csv")

        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
        ax.set_title(f"{model_name.replace('_', ' ')} Confusion Matrix\nChronological 70:30 split")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"confusion_matrix_{model_name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        if model_name == "Random_Forest":
            importances = pd.DataFrame({
                "Feature": X_all.columns,
                "Importance": model.feature_importances_,
            }).sort_values("Importance", ascending=False)
            importances.to_csv(RESULTS_DIR / "random_forest_feature_importance.csv", index=False)
            top = importances.head(20).sort_values("Importance")
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.barh(top["Feature"], top["Importance"])
            ax.set_title("Random Forest: Top 20 Feature Importances")
            ax.set_xlabel("Feature importance")
            fig.tight_layout()
            fig.savefig(FIG_DIR / "random_forest_feature_importance.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(RESULTS_DIR / "classifier_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(RESULTS_DIR / "classifier_predictions.csv", index=False)
    pd.DataFrame(report_rows).to_csv(RESULTS_DIR / "classification_report_by_class.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(metrics_df["Model"], metrics_df["Accuracy_percent"], label="Accuracy")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Classifier Accuracy on Chronological Holdout")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "classifier_accuracy_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return metrics_df, X_all, model_specs


def run_speed_transfer_test(segment_df):
    """Train on first 70% of 100%-command runs; test on held-out tails and all Healthy_80."""
    subset = segment_df[segment_df["Condition"].isin(["Healthy_100", "Faulty_100", "Healthy_80"])].copy()
    meta_cols = ["Condition", "Segment", "Start_Time_s", "End_Time_s", "Sampling_Rate_Hz"]
    feature_cols = [c for c in subset.columns if c not in meta_cols]
    X = subset[feature_cols].replace([np.inf, -np.inf], np.nan).dropna(axis=1)
    y = subset["Condition"].map({
        "Healthy_100": "Healthy", "Healthy_80": "Healthy", "Faulty_100": "Faulty"
    })

    train_idx, test_idx = [], []
    group_for_idx = {}
    for condition in ["Healthy_100", "Faulty_100"]:
        indices = subset.index[subset["Condition"] == condition].tolist()
        split_at = int(np.floor(0.70 * len(indices)))
        if len(indices) >= 2:
            split_at = min(max(split_at, 1), len(indices) - 1)
        train_idx.extend(indices[:split_at])
        for idx in indices[split_at:]:
            test_idx.append(idx)
            group_for_idx[idx] = f"{condition}_heldout"
    healthy80_idx = subset.index[subset["Condition"] == "Healthy_80"].tolist()
    test_idx.extend(healthy80_idx)
    for idx in healthy80_idx:
        group_for_idx[idx] = "Healthy_80_speed_transfer"

    results = []
    predictions_rows = []
    models = {
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        "Random_Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced", max_features="sqrt"),
    }

    for model_name, model in models.items():
        model.fit(X.loc[train_idx], y.loc[train_idx])
        pred = model.predict(X.loc[test_idx])
        truth = y.loc[test_idx]
        results.append({
            "Model": model_name,
            "Test_Set": "Held-out tails of Healthy_100/Faulty_100 plus all Healthy_80",
            "Overall_Accuracy_percent": 100 * accuracy_score(truth, pred),
            "Overall_Balanced_Accuracy_percent": 100 * balanced_accuracy_score(truth, pred),
        })
        for idx, actual, predicted in zip(test_idx, truth, pred):
            predictions_rows.append({
                "Model": model_name,
                "Test_Group": group_for_idx[idx],
                "True_State": actual,
                "Predicted_State": predicted,
                "Segment": int(subset.loc[idx, "Segment"]),
                "Start_Time_s": float(subset.loc[idx, "Start_Time_s"]),
            })

        # Summarise how frequently Healthy_80 is incorrectly called Faulty.
        y80 = np.array(["Healthy"] * len(healthy80_idx))
        p80 = model.predict(X.loc[healthy80_idx])
        results[-1]["Healthy_80_Correct_Healthy_percent"] = 100 * accuracy_score(y80, p80)
        results[-1]["Healthy_80_False_Faulty_Count"] = int(np.sum(p80 == "Faulty"))
        results[-1]["Healthy_80_Segment_Count"] = len(healthy80_idx)

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_DIR / "speed_transfer_robustness_metrics.csv", index=False)
    pred_df = pd.DataFrame(predictions_rows)
    pred_df.to_csv(RESULTS_DIR / "speed_transfer_predictions.csv", index=False)

    # Plot Healthy_80 misclassification rate by model.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(results_df["Model"], results_df["Healthy_80_Correct_Healthy_percent"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Healthy 80% segments correctly labelled healthy (%)")
    ax.set_title("Speed-Transfer Check: Healthy 80% Recording")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "healthy80_speed_transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return results_df


def write_summary(quality_df, overall_df, fft_df, win_df, sampling_df, classifier_df, robustness_df, segment_df):
    lines = []
    lines.append("LOW-COST VIBRATION SPECTRUM ANALYSIS — GENERATED RESULTS")
    lines.append("=" * 62)
    lines.append("")
    lines.append("INPUT RECORDINGS")
    for _, row in quality_df.iterrows():
        lines.append(
            f"{row['Condition']}: {int(row['Original_Samples'])} original samples; "
            f"{row['Sampling_Rate_Hz']:.3f} Hz estimated; "
            f"{int(row['Flagged_Identical_Axis_Rows_Original'])} identical-axis flagged rows."
        )
    lines.append("")
    lines.append("OVERALL RMS (m/s^2)")
    lines.append(overall_df[["Condition", "RMS_X_m_s2", "RMS_Y_m_s2", "RMS_Z_m_s2", "Overall_RMS_3axis_m_s2"]].round(4).to_string(index=False))
    lines.append("")
    lines.append(f"SEGMENT DATASET: {len(segment_df)} non-overlapping 5.12-second segments for classification.")
    lines.append("")
    lines.append("FFT LENGTH EXPERIMENT (X axis, Welch PSD)")
    lines.append(fft_df.round(4).to_string(index=False))
    lines.append("")
    lines.append("WINDOWING EXPERIMENT (512-sample X-axis segments)")
    lines.append(win_df.round(4).to_string(index=False))
    lines.append("")
    lines.append("SAMPLING-RATE EXPERIMENT")
    lines.append(sampling_df.round(4).to_string(index=False))
    lines.append("")
    lines.append("FOUR-CLASS CLASSIFICATION: chronological split within each of the four recordings")
    lines.append(classifier_df.round(3).to_string(index=False))
    lines.append("")
    lines.append("SPEED-TRANSFER TEST: train on 100% runs; evaluate held-out tails and the full Healthy_80 run")
    lines.append(robustness_df.round(3).to_string(index=False))
    lines.append("")
    lines.append("INTERPRETATION LIMITATIONS")
    lines.append("- There is one recording for each condition; segments from one run are not independent repeat experiments.")
    lines.append("- Chronological holdout is a within-recording preliminary check, not external validation on a new run or machine.")
    lines.append("- The Healthy_80 transfer check tests speed transfer for one specific recording only.")
    lines.append("- Commanded PWM percentages are not measured RPM.")
    lines.append("- At approximately 100 Hz, the Nyquist frequency is approximately 50 Hz. At 50 Hz sampling it is 25 Hz; at 25 Hz sampling it is 12.5 Hz.")
    lines.append("- The identical-axis row flag is a data-quality heuristic; its cause is not established by the CSV alone.")
    (RESULTS_DIR / "RESULTS_SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    loaded, quality_df, overall_df, peaks_df = load_and_prepare()
    save_time_and_frequency_figures(loaded, overall_df)

    segment_df = segment_feature_table(loaded, overlap=0.0)
    fft_df = run_fft_length_experiment(loaded)
    window_df = run_windowing_experiment(loaded)
    sampling_df = run_sampling_rate_experiment(loaded)
    classifier_df, X, models = fit_four_class_models(segment_df)
    robustness_df = run_speed_transfer_test(segment_df)

    write_summary(quality_df, overall_df, fft_df, window_df, sampling_df,
                  classifier_df, robustness_df, segment_df)

    # Small machine-readable manifest of run configuration.
    config = {
        "startup_trim_seconds": STARTUP_TRIM_S,
        "segment_seconds": SEGMENT_SECONDS,
        "classifier_segment_overlap": 0.0,
        "classifier_split": "chronological 70:30 within each recording",
        "fft_lengths_samples": FFT_LENGTHS,
        "window_types": list(WINDOWS),
        "sampling_rates_hz": SAMPLING_RATES,
        "random_state": RANDOM_STATE,
        "input_files": FILES,
    }
    (RESULTS_DIR / "analysis_configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("Analysis completed successfully.")
    print(f"Project root: {ROOT}")
    print(f"Figures: {FIG_DIR}")
    print(f"Tables: {RESULTS_DIR}")
    print("\nOverall RMS summary:")
    print(overall_df[["Condition", "RMS_X_m_s2", "RMS_Y_m_s2", "RMS_Z_m_s2", "Overall_RMS_3axis_m_s2"]].round(4).to_string(index=False))
    print("\nClassifier metrics:")
    print(classifier_df.round(2).to_string(index=False))
    print("\nSpeed-transfer test:")
    print(robustness_df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
