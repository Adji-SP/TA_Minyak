# TA_Minyak

Essential oil color classification research: CIELAB, ANN, illumination robustness, reference boundaries and multimodal analysis.

## Notebooks
- `Minyak_reference_guided.ipynb`: comprehensive analysis with reference-guided comparison.
- `Minyak_complete_analysis.ipynb`: comprehensive baseline.
- `Minyak_combined_training.ipynb`: combined-dataset model training and export.
- `Minyak_unseen_test.ipynb`: external workbook evaluation.
- `Reference_guided_test.ipynb`: standalone reference classifier.
- `Minyak_illumination_test.ipynb`: illumination sensitivity experiment.
- `Minyak_extended (1).ipynb`, `revisi.ipynb`: earlier analysis notebooks.

Notebooks are committed with outputs cleared. Original executed notebooks, binary datasets, images and trained model files are retained in the full workspace archive, not in this repository.

## Setup
Use a Python virtual environment with Jupyter, numpy, pandas, scipy, scikit-learn, scikit-image, matplotlib, openpyxl, Pillow, joblib and OpenCV. Restore the original input files at the paths expected by each notebook before running.

## AISH touchscreen

On the Raspberry Pi, run `bash launch_hmi.sh` from this checkout after the one-time Python setup.

The [AISH HMI guide](aish_hmi/README.md) covers the Tkinter application, Raspberry Pi deployment, color and ethanol model artifacts, and paired-data fusion experiments.

## Research limitations
Labels are provisional and differ between acquisition datasets. The 35% holdout remains a boundary coverage problem. Grouped validation measures agreement with these labels, not independent physical color accuracy. The new workbook and duplicate image archive do not correspond. Multimodal pairing requires verified physical sample IDs.
