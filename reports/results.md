| Model | ROC-AUC | PR-AUC | KS | Brier | ECE | F1 @ val-tuned threshold |
|---|---|---|---|---|---|---|
| logreg | 0.7461 ± 0.0024 | 0.5054 ± 0.0092 | 0.4028 | 0.1426 | 0.0305 | 0.5239 |
| gbm | 0.7824 ± 0.0011 | 0.5637 ± 0.0063 | 0.4297 | 0.1335 | 0.0116 | 0.5423 |
| mlp | 0.7734 ± 0.0016 | 0.5483 ± 0.0044 | 0.4204 | 0.1359 | 0.0230 | 0.5381 |

Robustness (mean change in test ROC-AUC):

| Model | money_noise_10pct | money_noise_25pct | latest_status_missing |
|---|---|---|---|
| logreg | -0.0001 | -0.0003 | -0.0168 |
| gbm | -0.0013 | -0.0013 | -0.0375 |
| mlp | -0.0002 | -0.0011 | -0.0415 |
