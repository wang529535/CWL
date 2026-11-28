"""Score frozen predictions against isolated, ID-keyed targets."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .runtime import write_json


def _corr(pred, true, ranked=False):
    if len(pred) < 2:
        return None
    if ranked:
        pred, true = rankdata(pred), rankdata(true)
    a, b = pred - pred.mean(), true - true.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 1e-12 else None


def _mean_valid(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def validate_proportions(values, name):
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-5)):
        raise ValueError(f"{name} must be finite nonnegative row-normalized proportions.")


def evaluate(target_path: Path, spot_ids, types, pred, xyz, out: Path | None = None):
    with np.load(target_path) as target:
        reference_types, reference_ids = target["types"], target["spot_ids"]
        id_to_row = {value: i for i, value in enumerate(reference_ids)}
        type_to_col = {value: i for i, value in enumerate(reference_types)}
        if (len(set(spot_ids)) != len(spot_ids) or len(id_to_row) != len(reference_ids)
                or len(set(types)) != len(types) or set(types) != set(reference_types)):
            raise ValueError("Duplicate spot IDs or mismatched type dictionaries.")
        rows = [id_to_row[value] for value in spot_ids]
        columns = [type_to_col[value] for value in types]
        true = target["proportions"][np.ix_(rows, columns)]

    validate_proportions(pred, "Predictions")
    validate_proportions(true, "Targets")
    diff = pred.astype(np.float64) - true
    error = np.abs(diff)
    squared = diff ** 2
    tv = .5 * error.sum(axis=1)
    mixed = (true > 0).sum(axis=1)
    by_type = []
    for i, kind in enumerate(types):
        positive = true[:, i] > 0
        by_type.append({
            "type": str(kind), "mae": float(error[:, i].mean()), "rmse": float(np.sqrt(squared[:, i].mean())),
            "pearson": _corr(pred[:, i], true[:, i]), "spearman": _corr(pred[:, i], true[:, i], True),
            "positive_spots": int(positive.sum()), "true_mean": float(true[:, i].mean()),
            "predicted_mean": float(pred[:, i].mean()), "mean_bias": float(diff[:, i].mean()),
            "positive_spot_mae": float(error[positive, i].mean()) if positive.any() else None,
        })

    def strata(masks):
        return {name: {"spots": int(mask.sum()), "mae": float(error[mask].mean()),
                       "rmse": float(np.sqrt(squared[mask].mean())), "total_variation": float(tv[mask].mean())}
                for name, mask in masks.items() if mask.any()}

    depth = np.floor(xyz[:, 2] / 25).astype(int)
    _, neighbors = cKDTree(xyz).query(xyz, k=min(7, len(xyz)))
    if len(xyz) > 1:
        adjacent = neighbors[:, 1:]
        gradient = .5 * np.abs(true[:, None] - true[adjacent]).sum(axis=2).mean(axis=1)
        cross = np.abs(xyz[:, 2, None] - xyz[adjacent, 2]) >= 15
        cross_count = cross.sum(axis=1)
    else:
        gradient = np.zeros(1)
        cross_count = np.zeros(1, dtype=int)
    depth_edge = np.minimum(xyz[:, 2] - xyz[:, 2].min(), xyz[:, 2].max() - xyz[:, 2]) < 25
    mix = (pred + true) / 2
    js = .5 * (
        (pred * (np.log(np.maximum(pred, 1e-30)) - np.log(np.maximum(mix, 1e-30)))).sum(axis=1) +
        (true * (np.log(np.maximum(true, 1e-30)) - np.log(np.maximum(mix, 1e-30)))).sum(axis=1)
    )
    summary = {
        "spots": len(pred), "mae": float(error.mean()), "rmse": float(np.sqrt(squared.mean())),
        "mean_total_variation": float(tv.mean()), "mean_js_divergence": float(js.mean()),
        "macro_pearson": _mean_valid([x["pearson"] for x in by_type]),
        "macro_spearman": _mean_valid([x["spearman"] for x in by_type]),
        "pearson_supported_types": sum(x["pearson"] is not None for x in by_type),
        "spearman_supported_types": sum(x["spearman"] is not None for x in by_type),
        "per_type": by_type,
        "by_depth": strata({f"{band*25}–{(band+1)*25} um": depth == band for band in np.unique(depth)}),
        "by_mixture_richness": strata({str(i): mixed == i for i in np.unique(mixed)}),
        "by_z_boundary": strata({"surface_25_um": depth_edge, "interior": ~depth_edge}),
        "by_local_z_neighbors": strata({"none": cross_count == 0, "1-2": (cross_count > 0) & (cross_count < 3),
                                       "3+": cross_count >= 3}),
        "by_local_composition_gradient": strata({"lower_half": gradient <= np.median(gradient),
                                                 "upper_half": gradient > np.median(gradient)}),
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "metrics.json", summary)
        with (out / "per_spot.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["spot_id", "z_um", "types_present", "mae", "rmse", "total_variation",
                             "local_truth_gradient", "local_cross_depth_neighbors"])
            writer.writerows(zip(spot_ids, xyz[:, 2], mixed, error.mean(axis=1),
                                 np.sqrt(squared.mean(axis=1)), tv, gradient, cross_count, strict=True))
    return summary


def evaluate_file(cache: Path, split: str, prediction_path: Path, out: Path):
    with np.load(prediction_path) as prediction:
        return evaluate(cache / "targets" / f"{split}.npz", prediction["spot_ids"], prediction["types"],
                        prediction["proportions"], prediction["xyz"], out)
