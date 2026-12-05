# Low-Cost Vibration Spectrum Analysis and Machine-State Identification

A low-cost vibration acquisition and analysis project using an **ESP32-C3 Super Mini**, **MPU6050**, DC motor with fan, and L298N motor driver. The project records three-axis acceleration and compares four operating conditions using time-domain features, FFT/Welch spectral analysis, sampling/window experiments, and preliminary machine-learning classifiers.

## Repository contents

```text
Low_Cost_Vibration_Spectrum_Analysis/
├── analysis/
│   └── analyze_vibration.py       # Complete, reproducible analysis pipeline
├── data/
│   ├── raw/                       # Four original logger CSVs; not modified
│   └── processed/
│       └── all_conditions_processed.csv
├── firmware/
│   └── ESP32_C3_MPU6050_Vibration_Logger.ino
├── results/
│   ├── figures/                   # All generated result graphs
│   ├── vibration_features.csv
│   ├── fft_dominant_peaks.csv
│   ├── segment_features.csv
│   ├── fft_length_comparison.csv
│   ├── fft_window_comparison.csv
│   ├── sampling_rate_comparison.csv
│   ├── classifier_metrics.csv
│   ├── confusion_matrix_*.csv
│   ├── speed_transfer_robustness_metrics.csv
│   └── RESULTS_SUMMARY.txt
├── Vibration_Analysis_Colab.ipynb # Colab runner for the complete pipeline
├── PROJECT_REPORT.md
├── requirements.txt
└── .gitignore
```

## Hardware and wiring

| Module | Connection | Destination |
|---|---|---|
| MPU6050 | VCC | 3.3 V |
| MPU6050 | GND | GND |
| MPU6050 | SDA | ESP32-C3 GPIO 4 |
| MPU6050 | SCL | ESP32-C3 GPIO 5 |
| L298N | ENA | ESP32-C3 GPIO 6 (remove ENA jumper when using PWM) |
| L298N | IN1 | ESP32-C3 GPIO 7 |
| L298N | IN2 | ESP32-C3 GPIO 10 |
| Motor | OUT1 / OUT2 | L298N motor outputs |

Connect ESP32-C3 GND and L298N GND together. Power the ESP32-C3 over USB and power the motor through the motor driver's motor-supply input. Do not power the motor directly from an ESP32 GPIO. Check the motor driver's supply limits and wiring before applying power.

## Included data

Four original recordings are included under `data/raw/`:

- `Motor_OFF.csv`
- `Healthy_100.csv`
- `Healthy_80.csv`
- `Faulty_100.csv`

Each raw CSV contains `Time_ms`, `Speed_percent`, `Accel_X`, `Accel_Y`, and `Accel_Z`. The acceleration values are in m/s². The raw files are preserved unchanged.

The analysis removes the first two seconds of each recording to reduce startup/settling effects. In the `Healthy_80` recording, four rows where all three acceleration axes are identical are flagged as suspicious. The raw acceleration columns remain unchanged; separate analysis columns interpolate those four points so that they do not create discontinuities in the analysis signal. This flag is a data-quality heuristic; the CSV alone does not establish the cause.

## Run the analysis on Windows or Linux

Use Python 3.10 or later. Open a terminal in the repository root and run:

```bash
python -m pip install -r requirements.txt
python analysis/analyze_vibration.py
```

On Windows, the Python launcher can also be used:

```cmd
py -m pip install -r requirements.txt
py analysis\analyze_vibration.py
```

The script reads only the four files in `data/raw/` and regenerates the processed dataset, CSV result tables, figures and `results/RESULTS_SUMMARY.txt`.

## Run using Google Colab

Open `Vibration_Analysis_Colab.ipynb` in Google Colab. Run its cells in order. The notebook asks you to upload this project ZIP, installs the listed packages, runs `analysis/analyze_vibration.py`, displays the result summary and figures, and lets you download the generated results folder as a ZIP.

## Analyses included

1. **Time-domain plots and features:** mean-centred acceleration, RMS, standard deviation, peak, peak-to-peak, crest factor, skewness and kurtosis.
2. **FFT:** one-sided Hann-windowed magnitude spectra and dominant-frequency estimates.
3. **Welch PSD:** smoothed power spectral density for the three axes of the healthy-100% and faulty-100% recordings.
4. **FFT length:** Welch segment lengths of 256, 512 and 1024 samples.
5. **Windowing:** Hann and rectangular windows on the same 512-sample X-axis segment; the CSV also reports a simple energy-outside-peak-bin measure. This measure is descriptive, not a universal leakage score.
6. **Sampling rate:** 100, 50 and 25 Hz comparisons. Lower-rate signals are created using polyphase resampling with anti-alias filtering.
7. **Four-class classification:** RBF SVM and Random Forest using non-overlapping 5.12-second feature segments. The first 70% of each recording is used for training and the final 30% for testing (chronological split within each recording).
8. **Speed-transfer check:** binary healthy/faulty models are trained using the first 70% of the 100%-command healthy and faulty recordings, then evaluated on their held-out tails and the full Healthy_80 recording.

## Key measured results

Overall three-axis RMS from the supplied recordings:

| Condition | X RMS (m/s²) | Y RMS (m/s²) | Z RMS (m/s²) | Overall RMS (m/s²) |
|---|---:|---:|---:|---:|
| Motor_OFF | 0.0208 | 0.0215 | 0.0327 | 0.0256 |
| Healthy_100 | 1.1194 | 0.8306 | 0.4274 | 0.8418 |
| Healthy_80 | 0.5502 | 0.2914 | 0.1741 | 0.3732 |
| Faulty_100 | 0.7044 | 0.4800 | 0.3633 | 0.5350 |

The motor-off recording has the lowest measured RMS. In this particular dataset, **Healthy_100 RMS is higher than Faulty_100 RMS**. Do not claim that the faulty condition necessarily has higher RMS.

Preliminary four-class chronological holdout results:

| Model | Accuracy | Balanced accuracy | Training segments | Test segments |
|---|---:|---:|---:|---:|
| RBF SVM | 64.71% | 66.25% | 30 | 17 |
| Random Forest | 76.47% | 77.50% | 30 | 17 |

The separate speed-transfer check revealed poor transfer to the single `Healthy_80` recording: SVM correctly labelled 1 of 14 Healthy_80 segments as healthy (7.14%); Random Forest correctly labelled 0 of 14 (0%). This is an important limitation, not a successful robustness result. See `PROJECT_REPORT.md`, `results/classifier_metrics.csv`, and `results/speed_transfer_robustness_metrics.csv`.

## Important interpretation limits

- There is only one recording for each operating condition. Segments from one recording are not independent repeat experiments.
- The chronological 70:30 split is a preliminary within-recording evaluation, not external validation on a new run, fan, mounting arrangement, or machine.
- The four-class scores should not be presented as validated real-world fault-detection accuracy.
- The Healthy_80 transfer test shows that this small dataset does not support a robust claim across operating speed.
- Sampling is approximately 100 Hz, so the Nyquist limit is approximately 50 Hz. At 50 Hz sampling the Nyquist limit is 25 Hz; at 25 Hz sampling it is 12.5 Hz.
- `Speed_percent` is the PWM command, not measured RPM.
- More repeated recordings, measured RPM, better controlled sensor mounting and a higher sampling rate would be needed for stronger fault-detection validation.

## Firmware note

The included sketch is a reference logger for the stated wiring and Arduino-ESP32 core 3.x LEDC API. It requires the I2Cdevlib `MPU6050` library. Confirm the installed board core and library versions before compiling.
