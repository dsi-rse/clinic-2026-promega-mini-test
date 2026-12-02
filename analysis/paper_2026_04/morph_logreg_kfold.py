#!/usr/bin/env python3
"""Morphology LogReg on the 133-organoid cohort, reusing combined_kfold's folds.

Reads organoids, seeds and fold assignments from
``analysis_output/images/combined_results_kfold_series_idor_133_{day}.json`` so the folds are
identical to the image / morphology-LGBM / metabolite runs. Organoids with no morphology row on a
day (Dy17: 2) are not predicted (NaN OOF) and are logged at WARNING.

Output: analysis_output/morphology/morph_logreg_133.json (per day: ``repeat_details`` with
``oof_probs.morph_logreg`` plus per-repeat balanced accuracy on the organoids that have features).

Usage:
    make run ARGS="-m analysis.paper_2026_04.morph_logreg_kfold"
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

from analysis.multimodel.morphology_train import _features_for_day, _load_morph_df
from pipeline.data_loader import (
    ANALYSIS_OUTPUT_DIR,
    DAY_ORDER,
    OrganoidDataset,
    idor_ba1_ba2_filters,
    require_complete_series,
)

from .met_lgbm_logreg_kfold import _train_logreg_fold

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)

ALL_DATA_PATH = "data/all_data.json"
EXPECTED_N = 133
FOLDS_TEMPLATE = "analysis_output/images/combined_results_kfold_series_idor_133_{day}.json"
OUT = ANALYSIS_OUTPUT_DIR / "morphology" / "morph_logreg_133.json"


def run_day(day: str, ds: OrganoidDataset, fold_spec: list[dict]) -> dict:
    ids = list(fold_spec[0]["org_ids"])
    y = np.array(fold_spec[0]["true_labels"], dtype=int)
    assert len(ids) == EXPECTED_N, f"{day}: n={len(ids)}, expected {EXPECTED_N}"
    X_m, y_m, _, m_ids = _features_for_day(ds, _load_morph_df(), day)
    pos = {o: i for i, o in enumerate(m_ids)}
    has = np.array([o in pos for o in ids])
    if (~has).any():
        logger.warning(
            "[%s] %d organoid(s) without morphology: %s",
            day,
            int((~has).sum()),
            [o for o, h in zip(ids, has, strict=True) if not h],
        )
    X = np.full((len(ids), X_m.shape[1]), np.nan)
    for i, o in enumerate(ids):
        if o in pos:
            X[i] = X_m[pos[o]]
            assert y_m[pos[o]] == y[i], f"{day} {o}: label mismatch"
    n_folds = int(max(fold_spec[0]["fold_assignments"])) + 1
    details, bas = [], []
    for rep, spec in enumerate(fold_spec):
        assert spec["org_ids"] == ids, "organoid order differs between repeats"
        rep_seed = int(spec["seed"])
        fa = np.array(spec["fold_assignments"])
        oof = np.full(len(ids), np.nan)
        for f in range(n_folds):
            tr, te = np.where(fa != f)[0], np.where(fa == f)[0]
            fold_seed = rep_seed + f * 97
            inner, _ = next(
                StratifiedShuffleSplit(1, test_size=0.15, random_state=fold_seed).split(tr, y[tr])
            )
            tr = tr[inner]
            tr, te = tr[has[tr]], te[has[te]]
            p = _train_logreg_fold(X[tr], y[tr], X[te], fold_seed)
            assert p is not None
            oof[te] = p
        v = ~np.isnan(oof)
        assert (v == has).all(), "OOF coverage differs from feature coverage"
        bas.append(float(balanced_accuracy_score(y[v], (oof[v] >= 0.5).astype(int))))
        details.append(
            {
                "seed": rep_seed,
                "org_ids": ids,
                "true_labels": y.tolist(),
                "fold_assignments": fa.tolist(),
                "oof_probs": {"morph_logreg": [None if np.isnan(p) else float(p) for p in oof]},
            }
        )
        print(f"  [{day}] rep {rep + 1}/{len(fold_spec)} BA={bas[-1]:.3f}", flush=True)
    return {
        "balanced_accuracy_mean": float(np.mean(bas)),
        "balanced_accuracy_std": float(np.std(bas)),
        "repeat_balanced_accuracies": bas,
        "repeat_details": details,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    ds = OrganoidDataset(
        ALL_DATA_PATH,
        splits=None,
        filters=[*idor_ba1_ba2_filters(), require_complete_series(drop_stitched=True)],
    )
    res: dict[str, dict] = {}
    for day in args.days or list(DAY_ORDER):
        fpath = Path(FOLDS_TEMPLATE.format(day=day))
        assert fpath.exists(), f"missing fold file {fpath}"
        spec = json.loads(fpath.read_text())[day]["repeat_details"]
        res[day] = run_day(day, ds, spec)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res))
    print(f"Saved -> {args.out}")
    for d, r in res.items():
        print(f"{d:<8}{r['balanced_accuracy_mean']:.3f} ± {r['balanced_accuracy_std']:.3f}")


if __name__ == "__main__":
    main()
