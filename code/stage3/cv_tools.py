"""Stage 3 training-only search and one validation confirmation for both controllers."""
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from folds import ROOT, FOLD_SEED, fold_path, load_folds

sys.path.insert(0, str(ROOT))
from harness import Dataset
from models import incremental_r2
from moeprs import MoEPRS
from stage2_baselines import load_experts


SEARCH_SPACE = {
    "n_pc": (2, 3, 5, 10),
    "l2_gate": (0.001, 0.01, 0.1, 1.0),
    "gate": ("linear", "quadratic"),
    "expert": ("linear", "power"),
}
MAX_BUDGET = 12


def configurations():
    return [dict(zip(SEARCH_SPACE, values)) for values in product(*SEARCH_SPACE.values())]


def make_evaluator(data, replicate, scores=None, budget=MAX_BUDGET):
    """Use the same fixed VIPRS panel as the Stage 2 suite when available."""
    d = Dataset(str(data), replicate)
    if scores is None:
        path = (ROOT / "results" / "stage1" / d.scenario
                / f"rep_{replicate:02d}" / "target_scores.csv")
        if path.is_file():
            scores = path
    d = load_experts(d, scores)
    if scores is None:
        weights = d.source_weights
        source = "supplied VIPRS weights"
    else:
        # The exported scores used full-training genotype scaling. Keep the
        # discovery weights fixed and reapply them with fold-specific scaling.
        path = Path(scores).with_name("source_weights.npz")
        with np.load(path) as archive:
            names = [f"{pop}_viprs" for pop in archive["populations"]]
            weights = archive["weights"][[names.index(name) for name in d.panel]]
        source = str(path)
        train = d.idx_train
        rebuilt = StandardScaler().fit_transform(project_scores(d.dosage[train], weights, slice(None)))
        if not np.allclose(rebuilt, d.S[train], atol=1e-6):
            raise ValueError("Stage 1 scores and weights do not match this training cohort")
    return TrainingCVEvaluator(d, budget, weights=weights, source=source)


def project_scores(dosage, weights, fit_rows):
    """Learn variant scaling on fit_rows and apply fixed source weights."""
    scaler = StandardScaler().fit(dosage[fit_rows])
    return scaler.transform(dosage) @ weights.T


class FrozenMoE:
    def __init__(self, config):
        self.config = config
        self.sscale = StandardScaler()

    def fit(self, S, C, y):
        s = self.sscale.fit_transform(S)
        # Stage 2 uses the supplied PCs directly. Rescaling them changes
        # the gate penalty and therefore the incumbent.
        self.model = MoEPRS(**self.config).fit(s, C, y)
        return self

    def predict(self, S, C):
        return self.model.predict(self.sscale.transform(S), C)

    def genetic(self, S, C):
        s = self.sscale.transform(S)
        return (self.model.mixing(C) * self.model._expert_basis(s) * self.model.gamma).sum(1)


def correlation(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class TrainingCVEvaluator:
    BASELINE = dict(n_pc=10, l2_gate=0.01, gate="linear", expert="linear")

    def __init__(self, dataset, budget=MAX_BUDGET, *,
                 weights=None, source="fixed score inputs"):
        if not 1 <= budget <= MAX_BUDGET:
            raise ValueError(f"Budget must be between 1 and {MAX_BUDGET}")
        self.started = time.monotonic()
        self.d = dataset
        self.budget = budget
        self.seed = FOLD_SEED
        self.weights = weights
        self.source = source
        self.used = self.fit_count = 0
        self.records = {}
        self.predictions = {}
        self.finalized = False
        self.S, _, self.C, self.y, self.ids = dataset.part("train")
        path = fold_path(dataset.scenario, dataset.replicate)
        self.fold_file = path.relative_to(ROOT).as_posix()
        self.fold_ids = load_folds(path, self.ids)
        order = np.argsort(self.ids)
        self.folds = []
        for fold in (1, 2, 3):
            held_out = self.fold_ids[order] == fold
            self.folds.append((order[~held_out], order[held_out]))
        self.fold_scores = []
        dosage = dataset.dosage[self.ids] if weights is not None else None
        for tr, _ in self.folds:
            scores = self.S if weights is None else project_scores(dosage, weights, tr)
            self.fold_scores.append(scores)
        self.baseline_name = self.evaluate(**self.BASELINE, reason="Required Stage 2 baseline")["name"]

    def evaluate(self, n_pc=10, l2_gate=0.01, gate="linear", expert="linear", reason=""):
        if self.finalized:
            raise RuntimeError("Search is finalized")
        config = dict(n_pc=n_pc, l2_gate=l2_gate, gate=gate, expert=expert)
        for key, value in config.items():
            if value not in SEARCH_SPACE[key] or isinstance(value, bool):
                raise ValueError(f"Unsupported {key}. Choose from {SEARCH_SPACE[key]}")
        config["n_pc"] = int(n_pc)
        name = f"pc{int(n_pc)}_l2{l2_gate:g}_{gate}_{expert}"
        if name in self.records:
            return self.records[name]
        if self.used >= self.budget:
            raise RuntimeError("Candidate budget exhausted")
        self.used += 1
        start = time.monotonic()
        pred = np.full(len(self.y), np.nan)
        genetic = np.empty_like(pred)
        try:
            for (tr, va), scores in zip(self.folds, self.fold_scores):
                self.fit_count += 1
                m = FrozenMoE(config).fit(scores[tr], self.C[tr], self.y[tr])
                pred[va] = m.predict(scores[va], self.C[va])
                genetic[va] = m.genetic(scores[va], self.C[va])
            if not np.isfinite(pred).all():
                raise ValueError("Missing or nonfinite OOF predictions")
            baseline = self.predictions[self.baseline_name] if self.predictions else pred
            gain = (self.y - baseline)**2 - (self.y - pred)**2
            residual = self.y - pred
            pc1 = self.C[:, 2]
            regions = np.array_split(np.argsort(pc1), 3)
            rec = {
                "ok": True,
                "oof_incremental_r2": float(incremental_r2(self.y, pred, self.C)),
                "oof_mse": float(np.mean(residual**2)),
                "paired_mse_gain": float(gain.mean()),
                "conditional_gain_se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
                "residual_pc1_correlation": correlation(residual, pc1),
                "residual_genetic_squared_correlation": correlation(residual, genetic**2),
                "residual_genetic_pc1_correlation": correlation(residual, genetic * pc1),
                "pc1_tercile_mse_gains": [float(gain[idx].mean()) for idx in regions],
                "fold_mse": [float(np.mean(residual[va]**2)) for _, va in self.folds],
            }
            self.predictions[name] = pred
        except Exception as exc:
            if not self.predictions:
                raise RuntimeError("Baseline fitting failed") from exc
            rec = {"ok": False, "error": str(exc)}
        rec.update(name=name, config=config, reason=reason, seconds=time.monotonic() - start,
                   candidate_evaluations_used=self.used, total_fit_attempts=self.fit_count)
        self.records[name] = rec
        return rec

    def history(self):
        return {"experiments": list(self.records.values()), "remaining": self.budget - self.used}

    def finalize(self, name, out):
        if self.finalized:
            raise RuntimeError("Confirmation is available only once")
        if name not in self.predictions:
            raise ValueError("Choose an evaluated successful candidate")
        self.finalized = True
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"iid": self.ids, "fold": self.fold_ids, **self.predictions}).sort_values(
            "iid").to_csv(out / "oof_predictions.csv", index=False)
        search_fits = self.fit_count
        Sv, _, Cv, yv, iv = self.d.part("val")
        S = self.S
        if self.weights is not None:
            scores = project_scores(self.d.dosage, self.weights, self.ids)
            S, Sv = scores[self.ids], scores[iv]
        models, metrics = {}, {}
        for key in dict.fromkeys([self.baseline_name, name]):
            self.fit_count += 1
            m = FrozenMoE(self.records[key]["config"]).fit(S, self.C, self.y)
            pv = m.predict(Sv, Cv)
            if not np.isfinite(pv).all():
                raise ValueError(f"Nonfinite validation predictions for {key}")
            metrics[key] = {
                "validation_mse": float(np.mean((yv - pv)**2)),
                "validation_incremental_r2": float(incremental_r2(yv, pv, Cv)),
                "calibration_slope": float(np.polyfit(pv, yv, 1)[0]) if pv.std() > 1e-9 else None,
                "pc1_tercile_incremental_r2": [
                    float(incremental_r2(yv[idx], pv[idx], Cv[idx]))
                    for idx in np.array_split(np.argsort(Cv[:, 2]), 3)
                ],
            }
            models[key] = m
        chosen = name
        if metrics[name]["validation_mse"] > metrics[self.baseline_name]["validation_mse"]:
            chosen = self.baseline_name
        St, _, Ct, _, it = self.d.part("test")
        if self.weights is not None:
            St = scores[it]
        for label, key in [("stage2_moe", self.baseline_name), ("selected", chosen)]:
            pt = models[key].predict(St, Ct)
            if not np.isfinite(pt).all():
                raise ValueError(f"Nonfinite test predictions for {key}")
            pd.DataFrame({"iid": it, "prediction": pt}).to_csv(
                out / f"{label}_predictions.csv", index=False)
        result = {
            "scenario": self.d.scenario, "replicate": self.d.replicate,
            "experts": self.source, "budget": self.budget,
            "fold_file": self.fold_file, "fold_seed": self.seed,
            "proposed": name, "selected": chosen, "confirmation": metrics,
            "confirmation_rule": "fallback if validation MSE is worse than Stage 2",
            "candidate_evaluations": self.used, "search_fit_attempts": search_fits,
            "fit_attempts": self.fit_count, "seconds": time.monotonic() - self.started,
            "experiments": list(self.records.values()),
        }
        (out / "cv_results.json").write_text(json.dumps(result, indent=2))
        return result
