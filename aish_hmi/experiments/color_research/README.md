# Six-feature ANN evaluation

The 1,100 rows of `DATA 1126` were evaluated by holding out one of the 11 ethanol concentrations at a time. The ANNs use the numeric color target `Numerik`. Each scaler was fitted inside its training partition. Adam's selected epoch and the learned ensemble weights came from the inner grouped validation predictions. The image audit found 1,100 distinct decoded images and no rounded RGB triples shared across concentration groups. Independent physical specimens and acquisition sessions have yet to be verified.

| Features | Adam accuracy | L-BFGS accuracy |
| --- | ---: | ---: |
| RGB | 91.18% | 91.45% |
| Normalized linear RGB | 54.64% | 52.18% |
| CIELAB | 66.64% | 89.18% |
| a*, b* | 49.55% | 45.82% |
| RGB + CIELAB | 91.18% | 91.09% |
| Chromaticity + hue + saturation | 37.36% | 47.36% |

| Soft voting | Adam accuracy | L-BFGS accuracy |
| --- | ---: | ---: |
| Equal weights | 76.00% | 83.64% |
| Top three, equal weights | 91.09% | 91.09% |
| Fixed 60/20/20 | 91.09% | 91.18% |
| Learned | 91.18% | 91.45% |

The final learned weights assign effectively all weight to RGB for each solver. RGB L-BFGS and the learned L-BFGS ensemble both reached 88.22% balanced accuracy and 90.18% macro F1. Several L-BFGS fold fits emitted line-search warnings. The Adam protocol selects an epoch inside each outer training partition, so fixed-500-epoch historical figures are a separate comparison.

## The 35% holdout

RGB L-BFGS classified six of 100 rows correctly. It classified 94 of the 99 brownish-yellow labels as pale yellow. The learned L-BFGS ensemble also reached 6%. The six-feature protocol evaluates agreement with workbook color labels.

The earlier 99.45% RGB + CIELAB L-BFGS experiment used the string labels, which reverse the estimator's sorted class order compared with `Numerik`. A controlled refit on the same outer folds showed that the result was sensitive to that encoding.

| CIELAB conversion | Target | Overall correct | 35% correct |
| --- | --- | ---: | ---: |
| Earlier OpenCV mean-RGB Lab | String label | 1,094 / 1,100 | 100 / 100 |
| Earlier OpenCV mean-RGB Lab | Numeric class | 1,002 / 1,100 | 2 / 100 |
| Workbook reference Lab | String label | 1,099 / 1,100 | 99 / 100 |
| Workbook reference Lab | Numeric class | 1,002 / 1,100 | 2 / 100 |

[Metrics](metrics.csv) · [Confusion matrices](confusion_matrices.csv) · [Per-concentration results](per_concentration.csv) · [Individual predictions](predictions.csv) · [Ensemble weights](ensemble_weights.csv) · [Adam learning curves](learning_curves.svg) · [Epoch data](learning_curves.csv)
