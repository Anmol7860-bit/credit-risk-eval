# credit-risk-eval

Credit-default prediction with a **PyTorch tabular neural network**, benchmarked against logistic regression and gradient boosting, plus an **evaluation suite** that goes beyond accuracy. It checks calibration, credit-risk separation (KS), fairness across customer groups, and robustness to noisy or stale inputs, the checks a model needs before anyone relies on it in a regulated setting.

**Data:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009). It holds 30,000 Taiwanese card holders and 23 features: credit limit, demographics, 6 months of repayment status, bill amounts and payments. The default rate is 22.1%. The CSV is downloaded from a public GitHub mirror and checked against a SHA-256 hash, so every run uses identical data.

## Results

Test set = 20% held out and stratified. Mean ± std over 3 seeds. Decision thresholds are tuned on the validation set, never on test.

| Model | ROC-AUC | PR-AUC | KS | Brier | ECE | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.746 ± 0.002 | 0.505 ± 0.009 | 0.403 | 0.143 | 0.031 | 0.524 |
| Gradient boosting (HistGBM) | **0.782 ± 0.001** | **0.564 ± 0.006** | **0.430** | **0.134** | **0.012** | **0.542** |
| PyTorch MLP + embeddings | 0.773 ± 0.002 | 0.548 ± 0.004 | 0.420 | 0.136 | 0.023 | 0.538 |

95% bootstrap CI for test ROC-AUC (seed 0): MLP 0.757–0.786, GBM 0.769–0.797, LogReg 0.728–0.758.

**Robustness** (mean change in test ROC-AUC):

| Model | 10% noise on amounts | 25% noise on amounts | Latest repayment status missing |
|---|---|---|---|
| Logistic regression | −0.000 | −0.000 | −0.017 |
| Gradient boosting | −0.001 | −0.001 | −0.038 |
| PyTorch MLP | −0.000 | −0.001 | −0.042 |

A full run also writes per-group detail (`reports/fairness_detail_seed0.json`), all metrics (`reports/metrics.json`) and a reliability diagram (`reports/figures/calibration.png`).

### What the evaluation shows

- **The neural net beats the linear baseline but not gradient boosting.** That is what the tabular deep-learning literature usually finds (e.g. Grinsztajn et al., 2022). The MLP gains +0.027 ROC-AUC over logistic regression and trails GBM by about 0.009.
- **Calibration:** all three models are reasonably calibrated (ECE ≤ 0.03). Temperature scaling on the validation set gave T ≈ 0.98–1.02, so the MLP was already close to calibrated: ECE went 0.024 → 0.023 on average. This was measured rather than assumed.
- **Robustness:** noise on monetary amounts barely matters. Losing the single most recent repayment status (`PAY_0`) costs the flexible models 0.04 AUC, more than twice the linear model's loss. All models lean heavily on one feature, and a data-freshness problem would hurt the better models most.
- **Fairness slices** (MLP, seed 0, threshold tuned on validation):
  - Sex: the gap in defaulters caught (TPR) is under 1 point, and the flag-rate gap is 3.9 points. This roughly tracks the base-rate difference (24.2% vs 20.7%).
  - Age bands: TPR ranges 0.53–0.63, and the higher flag rate for 50+ matches their higher default rate (28.5%).
  - Education: the large headline gap comes from the "other" group. It has only 91 test customers and 9 defaulters, and AUC there is ~0.51. The result says **don't trust the model for this segment**, and the sample is too small to measure it. A model card should state this rather than average it away.

## How it works

```
src/crisk/
  data.py        download + checksum, schema validation, cleaning of undocumented category codes, stratified splits
  models.py      LogReg and HistGBM baselines; TabularMLP (PyTorch: embeddings + BatchNorm/Dropout MLP),
                 AdamW, early stopping on validation PR-AUC, temperature scaling (Guo et al., 2017)
  metrics.py     ROC/PR-AUC, KS, Brier, expected calibration error, bootstrap CIs, per-group TPR/FPR/flag-rate gaps
  robustness.py  stress scenarios: multiplicative noise on amounts, missing most-recent repayment status
  train.py       config-driven multi-seed run -> reports/metrics.json, results.md, calibration plot
configs/default.yaml   all hyperparameters and seeds
tests/                 11 unit + smoke tests (synthetic data, no download), run in GitHub Actions CI
```

Design choices:
- **Leakage control:** preprocessing is fit on train only. Early stopping, temperature scaling and threshold choice use validation only. Test is scored once.
- **Monetary features** use a signed log transform, then standardisation. Categorical features (sex, education, marital status) get learned embeddings in the MLP and native categorical splits in GBM.
- **Reproducibility:** fixed seeds, deterministic data order (a test checks the MLP gives identical outputs for the same seed), and a pinned data checksum.

## Run it

```bash
pip install -e ".[dev]"          # CPU PyTorch is enough; a full 3-seed run takes about 20 s on 2 cores
pytest -q                        # 11 tests
python -m crisk.train --config configs/default.yaml
```

## Model card (short)

- **Intended use:** a research and teaching benchmark for evaluating credit-default classifiers. Not for real lending decisions.
- **Data limits:** one Taiwanese bank, 2005, six months of history. Sex, age and education are in the data and are used here to *audit* the models. A production model would need legal review of whether such attributes may be used as inputs at all.
- **Known weaknesses:** heavy reliance on the latest repayment status, and unreliable performance on the small "other" education segment.

## Reference

Yeh, I-C. & Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
