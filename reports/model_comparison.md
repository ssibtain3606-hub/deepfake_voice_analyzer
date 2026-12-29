# Model Comparison Report — Local Demo Test (New CNN)

| Model | N | Thr | Accuracy | Precision | Recall | F1 | ROC-AUC | EER (%) | FP (Real→Fake) | FN (Fake→Real) | Avg ms/clip |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom CNN | 47 | 0.36 | 74.5% | 1.000 | 0.294 | 0.455 | 0.7373 | 32.65 | 0 | 12 | 200.0 |

## Score Distributions (Fake Probability)

| Model | Real Mean (Median) | Fake Mean (Median) |
| --- | :---: | :---: |
| Custom CNN | 0.040 (0.006) | 0.303 (0.041) |
