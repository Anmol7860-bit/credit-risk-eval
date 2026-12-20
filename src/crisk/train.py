"""End-to-end run: train every model over several seeds, evaluate on the held-out test set, write reports.

Usage:
    python -m crisk.train --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score

from . import data as D
from . import metrics as M
from .models import MLPClassifier, MLPConfig, gradient_boosting, logistic_regression
from .robustness import SCENARIOS

MODEL_NAMES = ["logreg", "gbm", "mlp"]


def fit_models(sp: D.Split, cfg: dict, seed: int) -> dict:
    models = {}
    lr = logistic_regression(seed).fit(sp.X_train, sp.y_train)
    models["logreg"] = lambda X, m=lr: m.predict_proba(X)[:, 1]

    gbm = gradient_boosting(seed).fit(sp.X_train.to_numpy(), sp.y_train)
    models["gbm"] = lambda X, m=gbm: m.predict_proba(X.to_numpy())[:, 1]

    mlp = MLPClassifier(MLPConfig(**cfg["mlp"]), seed).fit(sp.X_train, sp.y_train, sp.X_val, sp.y_val)
    models["mlp"] = lambda X, m=mlp: m.predict_proba(X)[:, 1]
    models["_mlp_obj"] = mlp
    return models


def run(cfg: dict) -> dict:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(cfg["output_dir"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = D.load(D.download(cfg["data"]["path"]))
    print(f"rows={len(df)} default_rate={df[D.TARGET].mean():.4f}")

    per_seed = {m: [] for m in MODEL_NAMES}
    robustness = {m: {s: [] for s in SCENARIOS} for m in MODEL_NAMES}
    fairness, final = {}, {}
    mlp_extra = []

    for seed in cfg["seeds"]:
        t0 = time.time()
        sp = D.split(df, cfg["data"]["test_size"], cfg["data"]["val_size"], seed)
        models = fit_models(sp, cfg, seed)
        mlp_obj = models.pop("_mlp_obj")
        p_raw_test = mlp_obj.predict_proba(sp.X_test, calibrated=False)[:, 1]
        mlp_extra.append(
            {
                "seed": seed,
                "best_epoch": mlp_obj.best_epoch,
                "temperature": mlp_obj.temperature,
                "ece_before_temp_scaling": M.expected_calibration_error(sp.y_test, p_raw_test),
            }
        )
        for name in MODEL_NAMES:
            predict = models[name]
            thr = M.best_f1_threshold(sp.y_val, predict(sp.X_val))
            p_test = predict(sp.X_test)
            per_seed[name].append(M.summary(sp.y_test, p_test, thr))
            base_auc = roc_auc_score(sp.y_test, p_test)
            for sc, fn in SCENARIOS.items():
                auc = roc_auc_score(sp.y_test, predict(fn(sp.X_test, seed)))
                robustness[name][sc].append(auc - base_auc)
            if seed == cfg["seeds"][0]:
                final[name] = (p_test, thr)
                groups = {
                    "SEX": sp.X_test["SEX"].map({1: "male", 2: "female"}),
                    "EDUCATION": sp.X_test["EDUCATION"].map({1: "graduate", 2: "university", 3: "high_school", 4: "other"}),
                    "AGE_BAND": D.age_band(sp.X_test["AGE"]),
                }
                fairness[name] = {g: M.group_report(sp.y_test, p_test, groups[g], thr) for g in cfg["eval"]["slices"]}
        print(f"seed {seed} done in {time.time() - t0:.1f}s")

    # aggregate -----------------------------------------------------------
    sp0 = D.split(df, cfg["data"]["test_size"], cfg["data"]["val_size"], cfg["seeds"][0])
    results = {"n_rows": int(len(df)), "default_rate": float(df[D.TARGET].mean()), "seeds": cfg["seeds"], "models": {}}
    for name in MODEL_NAMES:
        frame = pd.DataFrame(per_seed[name])
        p0, _ = final[name]
        ci = M.bootstrap_ci(sp0.y_test, p0, n=cfg["eval"]["bootstrap_samples"], seed=0)
        results["models"][name] = {
            "mean": frame.mean().round(4).to_dict(),
            "std": frame.std(ddof=0).round(4).to_dict(),
            "roc_auc_95ci_seed0": [round(ci[0], 4), round(ci[1], 4)],
            "robustness_delta_auc": {s: round(float(np.mean(v)), 4) for s, v in robustness[name].items()},
            "fairness_gaps_seed0": {g: {k: round(v, 4) for k, v in r["gaps"].items()} for g, r in fairness[name].items()},
        }
    results["mlp_training"] = mlp_extra
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "fairness_detail_seed0.json").write_text(json.dumps(fairness, indent=2, default=float))
    _plots(sp0.y_test, final, out / "figures")
    _markdown(results, out / "results.md")
    return results


def _plots(y, final, figdir: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for name, (p, _) in final.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability diagram (test set, seed 0)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "calibration.png", dpi=130)
    plt.close(fig)


def _markdown(res: dict, path: Path):
    lines = [
        "| Model | ROC-AUC | PR-AUC | KS | Brier | ECE | F1 @ val-tuned threshold |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in res["models"].items():
        m, s = r["mean"], r["std"]
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} ± {s['roc_auc']:.4f} | {m['pr_auc']:.4f} ± {s['pr_auc']:.4f} | "
            f"{m['ks']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} | {m['f1']:.4f} |"
        )
    lines += ["", "Robustness (mean change in test ROC-AUC):", "", "| Model | " + " | ".join(next(iter(res["models"].values()))["robustness_delta_auc"]) + " |"]
    lines.append("|---" * (1 + len(next(iter(res["models"].values()))["robustness_delta_auc"])) + "|")
    for name, r in res["models"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v:+.4f}" for v in r["robustness_delta_auc"].values()) + " |")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", help="override seeds")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seeds:
        cfg["seeds"] = args.seeds
    res = run(cfg)
    print(json.dumps({k: v["mean"] for k, v in res["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
