# AISH / Citroscan touchscreen

Run commands from the repository root. The application uses the supplied COVER, MENU, WARNA, ETANOL and MULTIMODAL PNG backgrounds at 800 × 480. PROFILE uses a fallback message until `aish_hmi/assets/images/PENGEMBANG.png` is available. The color screen shows the live center crop and freezes the measured crop after capture. The refresh icon returns to the live crop, and the multimodal screen shows the same measured crop. The Pi profile requests MJPG at 1920 × 1080 and uses a 150 × 150 center crop, matching `capture25.py`. The saved measurement record includes the full frame and the crop coordinates.

## Debian 13 ARM64 setup

Install Python, Tk, and V4L2 tools using the OS package manager. Then install the application dependencies in a virtual environment.

```sh
sudo apt install python3-venv python3-tk v4l-utils
python3 -m venv .venv-aish
.venv-aish/bin/python -m pip install -r aish_hmi/requirements.txt
.venv-aish/bin/python -m aish_hmi --config aish_hmi/config.pi.json \
  --state "$HOME/.local/share/aish-hmi"
```

Prepare a wheelhouse on Debian 13 ARM64 before installing offline. Download the wheels with `.venv-aish/bin/python -m pip download --only-binary=:all: -r aish_hmi/requirements.txt -d wheelhouse`, then use `pip install --no-index --find-links wheelhouse -r aish_hmi/requirements.txt`. For a Raspberry Pi image with distro OpenCV installed, `python3 -m venv --system-site-packages .venv-aish` can use that OpenCV build if the runtime package versions for NumPy, SciPy and scikit-learn match the artifact manifests. Install either the distro ImageTk package or the pinned Pillow wheel for Tkinter image rendering. Internet access is unnecessary after installation. [Debian Tk package](https://packages.debian.org/trixie/python3-tk) · [Debian V4L2 tools](https://packages.debian.org/trixie/v4l-utils)

The Pi configuration uses the existing Citroscan sensor interpreter, driver, and model files in `~/Documents/citroscan` and `~/Documents/PLSR_Etanol`. Set these paths in a local config if the installation differs. Stop the legacy Citroscan UI before starting the new HMI so it has sole access to the acquisition hardware. The bridge loads the production model once and calls the existing `baca_sensor_etanol()` over the Pi’s I²C-connected AS7265x. The deployed driver uses gain 64, integration 49 cycles, the existing GPIO 17 illumination, and a three-second stabilization delay. The bridge records the 18 calibrated intensities in the channel order from the model config and runs the configured SNV, Savitzky–Golay, and 14-component PLSR. Both the driver file and the model/config have version fingerprints. Predictions outside the model’s declared 0–45% calibration range are rejected. The sensor quality input for fusion is the fraction of nonzero calibrated channels.

With `--config` omitted, the workstation HMI uses the packaged workbook model with the JSON adapter. The workbook PLSR and deployed Citroscan PLSR use different input schemas and preprocessing. The JSON adapter works with files under `--sensor-dir` or `<state>/sensor`. A service waits for `requests/<request_id>.json` and publishes `responses/<request_id>.json` by writing a temporary file beside it and renaming it after the write finishes. Copy the request’s `sample_id`, `request_id`, `schema`, `units` and `calibration_version`. Supply the following fields in the response.

| Field | Value |
| --- | --- |
| `timestamp` | ISO 8601 measurement time with UTC offset, recorded after the request |
| `features` | JSON object mapping `I410,I435,I460,I485,I510,I535,I560,I585,I610,I645,I680,I705,I730,I760,I810,I860,I900,I940` to positive finite workbook-schema intensities |
| `valid` | Boolean acquisition result |
| `quality` | Service-defined measured quality score in [0, 1] |
| `source_version` | Acquisition software/configuration version |

Send a reading only when the sample identified in the request is in the sensor. The adapter checks identity, freshness, units, version and feature validity. On a new capture, the HMI assigns a fresh sample ID. It never transfers the previous sample’s ethanol or fusion result to the new sample.

## Automatic startup and rollback

From the graphical session, first run the launch command interactively as the desktop user. For startup after login, create `~/.config/autostart/aish-hmi.desktop` with these contents, using your actual absolute paths. XDG autostart uses the current graphical session and its display credentials. [XDG autostart specification](https://specifications.freedesktop.org/autostart-spec/latest/)

```ini
[Desktop Entry]
Type=Application
Name=AISH Citroscan
Path=/home/aisfarah/aish-release
Exec=/home/aisfarah/aish-release/.venv-aish/bin/python -m aish_hmi --config /home/aisfarah/aish-release/aish_hmi/config.pi.json --state /home/aisfarah/.local/share/aish-hmi
Terminal=false
```

Keep each deployment in a versioned release directory and keep `--state` outside it. To roll back, quit the HMI with Escape, restore the previous desktop entry or repoint it to the previous release, then launch that release. Disabled startup can be represented by `Hidden=true` in the desktop entry. The HMI runs as the desktop user and does not require changes to existing SSH, VNC or Tailscale settings.

## Model deployment and evaluation

Deploy the model’s `.joblib` and `.json` manifest together by staging a versioned model directory and restarting the HMI with `--models` pointing to it. The manifest records versions, SHA-256 and validation metrics. Use artifacts from a trusted release and match the recorded NumPy, SciPy and scikit-learn versions. The Citroscan bridge independently uses the existing sensor/model virtual environment and requires the scikit-learn version recorded by Citroscan. [scikit-learn persistence](https://scikit-learn.org/stable/model_persistence.html)

- **RGB ANN.** Refit from all 1,100 labeled workbook rows. All 1,100 archived image means, rounded to 8-bit RGB, matched their workbook rows. Leave-one-concentration-out accuracy was **91.45%** and macro F1 was **90.18%**, measured against provisional spreadsheet labels. The optional RGB/CIELAB ensemble at 75/25 tied the RGB baseline on this split. Prediction probabilities appear beside the label. Grouped validation metrics appear in the evaluation boxes. Custom ensemble weights require their own validation.
- **CIELAB.** The HMI displays the mean of pixelwise float OpenCV CIELAB over the camera ROI. The ensemble’s CIELAB member uses CIELAB converted from rounded mean RGB, computed the same way in training and inference.
- **Workbook PLSR.** The packaged workstation model uses the workbook’s measured blank reference, log₁₀(I₀/I) absorbance and scaled two-component PLSR. Leave-one-series-out evaluation on 300 readings across 30 containers yielded MAE **7.30** and RMSE **8.95** percentage points. On the production Pi config, models and performance come from the Citroscan deployment.

Install the training dependencies and rebuild the packaged artifacts from the original data where available.

```sh
.venv-aish/bin/python -m pip install -r aish_hmi/requirements-training.txt
.venv-aish/bin/python -m aish_hmi.train color needed/DATASET.xlsx needed/SETDATA.zip
.venv-aish/bin/python -m aish_hmi.train ethanol 'needed/Hasil Pengambilan Dataa.xlsx'
```

### Epoch-based color experiments

Run the Adam trainer to compare RGB, CIELAB converted from rounded mean RGB, and RGB + CIELAB.

```sh
.venv-aish/bin/python -m aish_hmi.train_epochs needed/DATASET.xlsx needed/SETDATA.zip
```

Each outer fold holds out one concentration. The trainer selects its epoch using log loss across three grouped inner folds, with a cap of 500 epochs and patience of 30. It then refits on the outer training rows for the selected number of epochs. The trainer writes per-epoch loss and accuracy, selected epochs, out-of-fold predictions, per-concentration accuracy, and a bundle containing all three fitted models to `aish_hmi/experiments/color_adam`. The training command writes to this experiment directory by default. The current HMI loads its baseline model from `aish_hmi/models`.

Add `--compare-solvers` to train the same three variants with L-BFGS and compare equal, historical 75/25, and learned soft voting. For learned voting, each model contributes its class probability multiplied by its weight. The nonnegative weights sum to one and minimize log loss on the inner validation predictions. Each held-out concentration is scored with weights fitted without that concentration. The comparison directory contains the six fitted models and the per-fold and final weights.

An HMI configuration can select the learned weights with `"color": {"mode": "weighted"}` when loading the comparison color artifact. With `"mode": "single"`, use `"member": "lbfgs_rgb"` to select RGB L-BFGS from the comparison artifact, or `"member": "rgb"` to select RGB Adam. Install the comparison color files alongside the production files for any other modalities in the chosen model directory.

## Fusion experiment

The checked-in artifacts contain no fusion classifier. Train only once the paired measurements and the research target have been verified. Supply one CSV row per physical sample. Include `sample_id`, `independent_group`, `image_path` (a full camera frame relative to the CSV), `color_label`, `ethanol_reference` (measured/reference percentage), the 18 ordered intensity columns, and the separate research target label. For workbook intensity, also include `sensor_quality`. With Citroscan, spectral preprocessing comes from the exact production calibration directory and channel completeness provides the quality feature. Put samples that share a preparation or batch in the same independent group.

For example, substitute the verified column name for `RESEARCH_TARGET`.

```sh
.venv-aish/bin/python -m aish_hmi.train fusion verified_pairs.csv \
  "$HOME/Documents/PLSR_Etanol" --sensor-schema citroscan \
  --target RESEARCH_TARGET --approach hybrid --classifier logistic \
  --roi-size 150 --output models-review
```

The script evaluates early, late and hybrid fusion with logistic regression, ANN, random forest, gradient boosting and stacking. The outer fold holds out an entire independent group. For late/hybrid models, training rows receive out-of-fold color probabilities and ethanol estimates generated without their group. Stacking builds its meta-model from another level of grouped held-out predictions. The script writes `fusion_comparison.csv` and exports the explicitly selected candidate. Changes to the candidate based on this comparison call for a separate final evaluation on untouched samples. Deploy the chosen fusion files alongside the color pair and the matching ethanol configuration when ready.

## Troubleshooting and acceptance

- Run `v4l2-ctl --list-devices` and find the capture device. Codec and ISP entries alone cannot capture frames. Inspect its controls with `v4l2-ctl -d /dev/videoN --list-ctrls-menus`. Set the camera index, resolution, exposure, gain, auto controls, white balance and ROI in the HMI config. Auto/manual values depend on the driver. The application logs the result of each setting and the value read back, and records the actual frame size per capture. Confirm that control changes affect the live image on the bench.
- Use the camera icon in WARNA with the physical sample positioned in the ROI. Confirm that the picture freezes with the sample ID and a label and probability appear. If the image is too dark or clipped, check the illumination and exposure. Blur filtering is available but disabled by default because the ROI can contain uniform liquid.
- On ETANOL, start prediction with the same sample in the spectrometer. Check the sensor timestamp and measurement range. On MULTIMODAL, check that the photo, sample ID and timestamp match the capture. A missing modality or unavailable fusion model shows an incomplete status. Confirm that a new Capture clears both later results and that back navigation preserves the current sample.
- Keep `data/samples.sqlite3`, `data/samples/`, `captures/`, and CSV exports together. The color stream logs each captured sample and updates its measurements by ID. Saving a valid multimodal result writes an independent snapshot for that ID. Existing legacy CSVs are preserved and a `_v2` export is used with older headers. SQLite persists the counter and lets the HMI regenerate exports after interruption.
- Test camera disconnect/reconnect, invalid sensor data, saved-file traceability, and the actual 800 × 480 touchscreen. Automated integration tests run with `python -m unittest discover -s aish_hmi/tests -v` after installing the training requirements. The Tk test needs a graphical display and uses camera and fusion fixtures.

