# AISH / Citroscan touchscreen

Run commands from the repository root. The application uses the supplied COVER, MENU, WARNA, ETANOL and MULTIMODAL PNG backgrounds at 800 × 480. PROFILE uses a fallback message until `aish_hmi/assets/images/PENGEMBANG.png` is available. The color screen shows the live center crop and freezes the measured crop after capture. The refresh icon returns to the live crop, and the multimodal screen shows the same measured crop. The Pi profile requests MJPG at 1920 × 1080 and uses a 150 × 150 center crop, matching `capture25.py`. The saved measurement record includes the full frame and the crop coordinates.

## Debian 13 ARM64 setup

Install Python, Tk, and V4L2 tools using the OS package manager. Then install the application dependencies in a virtual environment.

```sh
sudo apt install python3-venv python3-tk v4l-utils
python3 -m venv .venv-aish
.venv-aish/bin/python -m pip install -r aish_hmi/requirements.txt
bash launch_hmi.sh
```

After updating the GitHub checkout, run `bash launch_hmi.sh` from the repository root. You can also pass the path to the script from another directory. The launcher finds the code and models in its own checkout and accepts either `.venv-aish` or `.venv` there. It uses the current display, or the Pi's shared desktop `:0` when launched over SSH. HMI options such as `--config` and `--models` can be passed directly to the launcher. Relative paths in these options start at the repository root. Measurements default to `~/.local/share/aish-hmi`.

Prepare a wheelhouse on Debian 13 ARM64 before installing offline. Download the wheels with `.venv-aish/bin/python -m pip download --only-binary=:all: -r aish_hmi/requirements.txt -d wheelhouse`, then use `pip install --no-index --find-links wheelhouse -r aish_hmi/requirements.txt`. For a Raspberry Pi image with distro OpenCV installed, `python3 -m venv --system-site-packages .venv-aish` can use that OpenCV build if the runtime package versions for NumPy, SciPy and scikit-learn match the artifact manifests. Install either the distro ImageTk package or the pinned Pillow wheel for Tkinter image rendering. Internet access is unnecessary after installation. [Debian Tk package](https://packages.debian.org/trixie/python3-tk) · [Debian V4L2 tools](https://packages.debian.org/trixie/v4l-utils)

The Pi configuration uses the existing Citroscan sensor interpreter, driver, and model files in `~/Documents/citroscan` and `~/Documents/PLSR_Etanol`. Set these paths in a local config if the installation differs. Stop the legacy Citroscan UI before starting the new HMI so it has sole access to the acquisition hardware. The bridge loads the production model once and calls the existing `baca_sensor_etanol()` over the Pi’s I²C-connected AS7265x. The deployed driver uses gain 64, integration 49 cycles, the existing GPIO 17 illumination, and a three-second stabilization delay. The bridge records the 18 calibrated intensities in the channel order from the model config and runs the configured SNV, Savitzky–Golay, and 14-component PLSR. Both the driver file and the model/config have version fingerprints. Predictions outside the model’s declared 0–45% calibration range are rejected.

With `--config` omitted, the workstation HMI uses the packaged workbook model with the JSON adapter. The workbook PLSR and deployed Citroscan PLSR use different input schemas and preprocessing. The JSON adapter works with files under `--sensor-dir` or `<state>/sensor`. A service waits for `requests/<request_id>.json` and publishes `responses/<request_id>.json` by writing a temporary file beside it and renaming it after the write finishes. Copy the request’s `sample_id`, `measurement_cycle`, `request_id`, `schema`, `units` and `calibration_version`. Supply the following fields in the response.

| Field | Value |
| --- | --- |
| `timestamp` | ISO 8601 measurement time with UTC offset, recorded after the request |
| `features` | JSON object mapping `I410,I435,I460,I485,I510,I535,I560,I585,I610,I645,I680,I705,I730,I760,I810,I860,I900,I940` to positive finite workbook-schema intensities |
| `valid` | Boolean acquisition result |
| `quality` | Service-defined measured quality score in [0, 1] |
| `source_version` | Acquisition software/configuration version |

Send a reading only when the sample identified in the request is in the sensor. The adapter checks identity, freshness, units, version and feature validity. On a new capture, the HMI assigns a fresh sample ID. It never transfers the previous sample’s ethanol or fusion result to the new sample.

## Raw data acquisition

Open **AKUISISI DATA** from MENU and select camera, AS7265x, or both. Set the sample label, number of repetitions, initial delay, interval between completed repetitions, and center ROI width and height. For the AS7265x, adjust gain, integration cycles, and LED stabilization time. The default batch has 25 repetitions and a one-second interval. The sensor starts at 64× gain, 49 integration cycles, and three seconds of stabilization. The gain and cycle controls use the sensor's supported values. [SparkFun AS7265x Python reference](https://docs.sparkfun.com/qwiic_as7265x_py/classqwiic__as7265x_1_1_qwiic_a_s7265x.html)

Each batch creates a new folder under `~/.local/share/aish-hmi/acquisition/` or the acquisition subfolder of your selected state directory. It contains lossless full frames in `frames/`, the exact crops in `roi/`, the readings and timestamps in `samples.csv`, and the batch settings and optional sample label in `metadata.json`. In sensor mode the CSV stores the 18 factory-calibrated intensities directly from the device. The acquisition path skips color features, absorbance, ANN inference, PLSR, and QC. The sensor bridge verifies the raw gain and integration settings and restores its previous settings before it handles another production reading.

**Hentikan** preserves completed repetitions. An in-progress sensor reading can finish before the batch stops. For comparable experiments, record a blank and reference sample at the same settings, keep illumination and sample placement fixed, and change one sensor setting at a time.

## Quality control

Position the same physical sample for the camera and spectrometer before tapping Capture in WARNA. Capture begins one cycle, saves the full camera frame, runs color inference, and starts ethanol measurement in the background. Open MULTIMODAL to see the measured crop, sample ID, color and ethanol status, and QC decision. A failed ethanol acquisition can be retried from ETANOL while the same physical sample is still in position. Tap **Detail** on WARNA or press **F2** for classifier scores, ensemble weights, model versions and connection information.

### Timed runs

Tap **MODE OTOMATIS** on **WARNA** for repeated color predictions or on **MULTIMODAL** for repeated color, ethanol, and QC measurements. Set the cycle count, initial delay, and waiting time after each cycle. A count of `0` continues until you tap **Hentikan**. The current measurement can finish before the run stops. The camera and sensor measure one sample per cycle. Keep the sample in position for the whole cycle, or swap it during the interval before the next cycle starts.

Each run writes `measurement-runs/<run-id>/results.csv` and `metadata.json` under the HMI state directory. Each cycle takes a fresh frame. The run CSV updates as cycles finish and includes the sample IDs, model outputs, timestamps, and any incomplete measurements. Each captured frame and its measurement metadata are saved under `captures/` and `data/samples/`. The standard `hasil_*.csv` exports refresh when the run ends. Final QC decisions require a configured acceptance policy and valid paired readings.

When the run ends, tap **Buka laporan** to open its `laporan.html`. This standalone file contains the run settings, QC counts, ethanol and ANN score trends, descriptive statistics, and every recorded cycle. Expand a cycle for the ROI thumbnail, RGB and CIELAB values, ANN member probabilities and ensemble weights, sensor channels and PLSR inputs, model versions, and the full recorded metadata. The original PNGs and machine-readable files remain in the state directory. Pass rate uses cycles with a QC decision as its denominator. Report statistics describe the run. Accuracy and ethanol prediction error require independent references.

For a previous or interrupted run, use `.venv-aish/bin/python -m aish_hmi.run_report /path/to/measurement-runs/<run-id>` to rebuild the report from the saved records. Runs with `observations.jsonl` preserve the original measurement values if a sample is later remeasured in the HMI.

Copy `aish_hmi/config.pi.json` to a local configuration file and add a `qc` object with these fields. Run `bash launch_hmi.sh --config /path/to/local-pi.json`.

| Field | Required value |
| --- | --- |
| `version` | Identifier for the validated acceptance criteria |
| `accepted_color_classes` | Approved list of class IDs using 0 for Kuning Pucat and 1 for Kuning Kecoklatan |
| `maximum_ethanol_percentage` | Validated maximum in percent, inclusive |
| `minimum_color_confidence` | Optional minimum ANN score from 0 to 1, inclusive |
| `fusion_method` | `AND` |
| `max_measurement_age_seconds` | Maximum age of either reading at decision time. The default is 30 seconds |

For legacy criteria that specify a strict or lower bound, set `ethanol_threshold` and `ethanol_operator` instead of `maximum_ethanol_percentage`. The supported operators are `lt`, `le`, `gt`, and `ge`. The maximum accepted reading is a research criterion. The 30-second default is an acquisition window used to reject stale readings.

After the measurements pass identity, timestamp, and validity checks, the written AND policy from Sections 3.7.5–3.7.6 returns **LAYAK** only when both modalities pass. The inconsistent third row of Table 3.7 is resolved as **color FAIL + ethanol PASS → TIDAK LAYAK**. A missing policy gives `CONFIGURATION_REQUIRED`. While the camera and ethanol sensor are working, the HMI displays `MEASURING`. The saved `qc` record uses `measurement_status` for cycle state and `final_result` for a completed `LAYAK` or `TIDAK LAYAK` decision. Color probabilities are stored in class ID order `[0, 1]`. The score beside the color label comes from the ANN. The QC decision is a rule result.

### Offline validation

Use workbook nominal concentrations only with the separate simulation command. It joins the workbook to saved out-of-fold ANN predictions and writes counts by concentration. With approved criteria unset, the simulation records `CONFIGURATION_REQUIRED` for valid pairs. It omits QC accuracy because the workbook contains color labels and ethanol concentrations.

```sh
.venv-aish/bin/python -m aish_hmi.fusion_validation simulate needed/DATASET.xlsx \
  --output aish_hmi/experiments/qc_reference_simulation
```

To score real paired measurements, collect independent laboratory ethanol values and QC labels in a CSV with columns `sample_id`, `measurement_cycle`, `reference_ethanol_percentage`, and `reference_qc_label`. Use `LAYAK` or `TIDAK LAYAK` for independently established QC labels. Leave it blank where only the reference ethanol value is available. Preserve leading zeros in the measurement cycle. Results include the number of pairs scored, MAE and RMSE in percentage points, and QC agreement metrics for eligible independent labels.

```sh
.venv-aish/bin/python -m aish_hmi.fusion_validation paired \
  "$HOME/.local/share/aish-hmi/data/samples" independent_references.csv \
  --output paired_qc_results
```

The checked-in reference simulation includes the held-out workbook color accuracy and identifies the separate workbook PLSR validation. The metrics for physical QC await independently labeled pairs.

## Automatic startup and rollback

From the graphical session, first run the launch command interactively as the desktop user. For startup after login, create `~/.config/autostart/aish-hmi.desktop` with these contents, using your actual absolute paths. XDG autostart uses the current graphical session and its display credentials. [XDG autostart specification](https://specifications.freedesktop.org/autostart-spec/latest/)

```ini
[Desktop Entry]
Type=Application
Name=AISH Citroscan
Exec=/usr/bin/bash /home/aisfarah/Documents/TA_Minyak/TA_Minyak/launch_hmi.sh
Terminal=false
```

For rollback, quit the HMI with Escape, restore the known-good Git revision in the checkout, then run the launcher again. Set `Hidden=true` in the desktop entry to disable automatic startup. Measurements are stored outside the checkout by default.

## Model deployment and evaluation

Deploy the model’s `.joblib` and `.json` manifest together by staging a versioned model directory and restarting the HMI with `--models` pointing to it. The manifest records versions, SHA-256 and validation metrics. Use artifacts from a trusted release and match the recorded NumPy, SciPy and scikit-learn versions. The Citroscan bridge independently uses the existing sensor/model virtual environment and requires the scikit-learn version recorded by Citroscan. [scikit-learn persistence](https://scikit-learn.org/stable/model_persistence.html)

- **Color ANNs.** The packaged bundle contains all six workbook feature sets for Adam and L-BFGS. The Pi profile selects RGB L-BFGS. It reached **91.45%** accuracy and **90.18%** macro F1 against the workbook labels. Validation metrics are recorded separately from per-capture probabilities.
- **CIELAB.** The HMI converts rounded mean RGB from the measurement ROI using the workbook's D65, 2° observer convention. The original pixelwise OpenCV Lab remains in the measurement metadata for comparison. All 1,100 rounded archive RGB means matched the workbook, and the reference CIELAB conversion reproduced every row within 1.2 × 10⁻¹³.
- **Workbook PLSR.** The packaged workstation model uses the workbook’s measured blank reference, log₁₀(I₀/I) absorbance and scaled two-component PLSR. Leave-one-series-out evaluation on 300 readings across 30 containers yielded MAE **7.30** and RMSE **8.95** percentage points. On the production Pi config, models and performance come from the Citroscan deployment.

Install the training dependencies and rebuild the packaged artifacts from the original data where available.

```sh
.venv-aish/bin/python -m pip install -r aish_hmi/requirements-training.txt
.venv-aish/bin/python -m aish_hmi.train_epochs needed/DATASET.xlsx needed/SETDATA.zip --research
.venv-aish/bin/python -m aish_hmi.train ethanol 'needed/Hasil Pengambilan Dataa.xlsx'
```

### Epoch-based color experiments

Run the Adam trainer to compare RGB, CIELAB converted from rounded mean RGB, and RGB + CIELAB.

```sh
.venv-aish/bin/python -m aish_hmi.train_epochs needed/DATASET.xlsx needed/SETDATA.zip
```

Each outer fold holds out one concentration. The trainer selects its epoch using log loss across three grouped inner folds, with a cap of 500 epochs and patience of 30. It then refits on the outer training rows for the selected number of epochs. The trainer writes per-epoch loss and accuracy, selected epochs, out-of-fold predictions, per-concentration accuracy, and a bundle containing all three fitted models to `aish_hmi/experiments/color_adam`. The training command writes to this experiment directory by default. The current HMI loads its baseline model from `aish_hmi/models`.

Add `--compare-solvers` to train the same three variants with L-BFGS and compare equal, historical 75/25, and learned soft voting. For learned voting, each model contributes its class probability multiplied by its weight. The nonnegative weights sum to one and minimize log loss on the inner validation predictions. Each held-out concentration is scored with weights fitted without that concentration. The comparison directory contains the six fitted models and the per-fold and final weights.

The `--research` run uses `Numerik` as the target. Its outputs, including all 20 evaluation methods, confusion matrices, epoch loss, and per-fold weights, are in [the research evaluation report](experiments/color_research/README.md). Set `color.mode` to `single`, `equal`, `top_three`, `fixed`, or `weighted` in the Pi config. Single-member examples are `lbfgs_rgb`, `lbfgs_lab`, and `lbfgs_rgb_lab`. For ensemble presets, set `color.ensemble_solver` to `adam` or `lbfgs`. The fixed preset uses 60/20/20 for RGB, CIELAB, and RGB + CIELAB. The final learned policy uses one stored weight set chosen from grouped out-of-fold predictions across the whole workbook.

## Troubleshooting and acceptance

- Run `.venv-aish/bin/python -m aish_hmi.diagnostics --controls` to list the C922 device and its V4L2 controls. The research references for exposure and gain were **−5** and **3**. The Pi profile leaves those controls unset until the Linux equivalents have been verified on the bench. The app logs requested controls and driver readback. Validate the capture setup at approximately 13.74 cm, 6500 K illumination, a 3.69 V LED supply, and 30 mL sample volume.
- Run `.venv-aish/bin/python -m aish_hmi.diagnostics --images /path/to/full-frame.png` on the Pi to report ROI-plus-inference latency and compare saved captures with the training RGB and CIELAB ranges. The HMI flags captures outside the observed training range.
- Use the camera icon in WARNA with the physical sample positioned in the ROI. Confirm that the picture freezes with the sample ID and a label and probability appear. If the image is too dark or clipped, check the illumination and exposure. Blur filtering is available but disabled by default because the ROI can contain uniform liquid.
- Check that the automated ethanol result uses the same sample ID and cycle as Capture. Check both signals against independently verified reference measurements before interpreting QC performance. Keep the color accuracy and any eventual QC accuracy separate.
- Keep `data/samples.sqlite3`, `data/samples/`, `captures/`, and CSV exports together. Completed readings are exported automatically. The database and per-sample JSON include criteria version, modality statuses, decision and errors. New CSV schemas receive a version suffix when an older export exists.
- Run `python -m unittest discover -s aish_hmi/tests -v` after installing the training requirements. The Tk integration test needs a graphical display and uses camera and sensor fixtures. Repeat the camera and sensor checks with the actual display and physical samples before using QC operationally.

