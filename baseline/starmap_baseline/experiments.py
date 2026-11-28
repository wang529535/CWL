"""Run controlled comparisons and profile real-data scaling in isolated processes."""

from __future__ import annotations

import copy
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from .engine import encode, expression_nnls, save_predictions, solve, train
from .evaluation import evaluate_file
from .runtime import Measurements, environment, read_json, write_json


def _settings(config, seed, loss, architecture="hybrid", graph_mode="3d_xyz"):
    setup = copy.deepcopy(config)
    setup["training"].update(seed=seed, local_weight=loss[0], spatial_weight=loss[1])
    setup["model"]["architecture"] = architecture
    setup["graph"]["mode"] = graph_mode
    return setup


def _query(cache, split, checkpoint, device, maximum, out, ot_candidates):
    out.mkdir(parents=True)
    measurements = Measurements(device)
    encoded = encode(cache, split, checkpoint, device, maximum, measurements)
    write_json(out / "representation.json", {"graph": encoded["graph"], "embedding": encoded["embedding"]})
    np.save(out / "sampled_cost.npy", encoded["preview_cost"])
    rows = {}
    for label, config in ot_candidates.items():
        result = out / label
        result.mkdir()
        prediction, diagnostics = solve(encoded, config, measurements)
        save_predictions(result / "prediction.npz", encoded, prediction)
        evaluation = evaluate_file(cache, split, result / "prediction.npz", result)
        write_json(result / "ot.json", {"config": config, "diagnostics": diagnostics})
        timing = dict(measurements.phases)
        write_json(result / "phases.json", timing)
        rows[label] = evaluation
    return rows


def _fit(cache, config, device, maximum, out):
    out.mkdir(parents=True)
    measured = Measurements(device)
    training = train(cache, config, device, out, maximum, measured)
    write_json(out / "phases.json", measured.phases)
    return training


def _summarize_conditions(results):
    summary = {}
    for condition, seeds in results.items():
        keys = ["mae", "rmse", "mean_total_variation", "macro_pearson", "macro_spearman"]
        def sample_stats(values):
            values = [v for v in values if v is not None]
            return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    } if values else {"mean": None, "sd": None}

        values = list(seeds.values())
        info = {key: sample_stats([row[key] for row in values]) for key in keys}
        info["seeds"] = {str(seed): {key: row[key] for key in keys} for seed, row in seeds.items()}
        summary[condition] = info
    return summary


def _spatial_gain(results):
    a, b = results["hybrid_xy"], results["hybrid_xyz"]
    def summarize(scores):
        return {"mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0}

    paired = {}
    for seed in a:
        xy, xyz = a[seed], b[seed]
        subgroups = ("by_depth", "by_mixture_richness", "by_z_boundary", "by_local_z_neighbors",
                     "by_local_composition_gradient")
        paired[str(seed)] = {
            "mae_xy_minus_xyz": xy["mae"] - xyz["mae"],
            "rmse_xy_minus_xyz": xy["rmse"] - xyz["rmse"],
            "relative_mae_gain_percent": 100 * (xy["mae"] - xyz["mae"]) / xy["mae"] if xy["mae"] else None,
            "by_type": {row["type"]: row["mae"] - other["mae"]
                        for row, other in zip(xy["per_type"], xyz["per_type"], strict=True)},
            "strata": {section: {group: metric["mae"] - xyz[section][group]["mae"]
                                 for group, metric in xy[section].items()} for section in subgroups},
        }
    rows = list(paired.values())
    return {"per_seed": paired,
            "overall": {k: summarize([row[k] for row in rows if row[k] is not None])
                        for k in ("mae_xy_minus_xyz", "rmse_xy_minus_xyz", "relative_mae_gain_percent")
                        if any(row[k] is not None for row in rows)},
            "by_type": {kind: summarize([row["by_type"][kind] for row in rows]) for kind in rows[0]["by_type"]},
            "strata": {group: {stratum: summarize([row["strata"][group][stratum] for row in rows])
                               for stratum in rows[0]["strata"][group]} for group in rows[0]["strata"]}}


def _plots(fits, tests, out, seed, types):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = ["shared_mlp", "hybrid_xyz", "independent"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for condition in labels:
        with (fits[condition] / "losses.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for ax, key in zip(axes, ("spot", "reference"), strict=True):
            ax.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows], label=condition)
            ax.set(title=f"{key.title()} reconstruction", xlabel="Epoch", ylabel="MSE")
    axes[0].legend()
    figure.savefig(out / "reconstruction.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(2, len(labels), figsize=(14, 7), layout="constrained")
    for i, condition in enumerate(labels):
        path = tests / condition / f"seed-{seed}"
        representation = read_json(path / "representation.json")
        cos = representation["embedding"]["reference_cosine_matrix"]
        sim = axes[0, i].imshow(cos, vmin=-1, vmax=1, cmap="coolwarm")
        axes[0, i].set(title=condition, ylabel="Type index", xlabel="Type index",
                       xticks=[0, len(types) - 1], yticks=[0, len(types) - 1])
        cost = axes[1, i].imshow(np.load(path / "sampled_cost.npy"), aspect="auto", vmin=0, vmax=2)
        axes[1, i].set(xlabel="Type index", ylabel="Sampled spot index", xticks=[0, len(types) - 1])
    figure.colorbar(sim, ax=axes[0].tolist(), label="Reference cosine similarity")
    figure.colorbar(cost, ax=axes[1].tolist(), label="Spot × type cosine cost")
    figure.savefig(out / "latent_diagnostics.png", dpi=150)
    plt.close(figure)


def run_experiments(cache, config, device, out, max_spots):
    seeds = config["experiment"]["seeds"]
    if len(set(seeds)) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("Experiments require at least two distinct seeds.")
    weight_local, weight_spatial = config["training"]["local_weight"], config["training"]["spatial_weight"]
    losses = {"reconstruction": (0.0, 0.0), "local": (weight_local, 0.0),
              "spatial": (0.0, weight_spatial), "both": (weight_local, weight_spatial)}
    base_ot = config["ot"]
    candidates = {
        "balanced_uniform": {**base_ot, "mode": "balanced", "b": "uniform"},
        "balanced_reference": {**base_ot, "mode": "balanced", "b": "reference_frequency"},
        "semirelaxed_reference": {**base_ot, "mode": "semirelaxed", "b": "reference_frequency"},
        "semirelaxed_weak_reference": {**base_ot, "mode": "semirelaxed", "b": "reference_frequency",
                                       "reference_tau": base_ot["reference_tau"] / 10},
    }
    if base_ot["a"] != "library_size":
        candidates["semirelaxed_library_size"] = {**candidates["semirelaxed_reference"], "a": "library_size"}
    metadata = {"env": environment(device), "base_config": config, "cache": str(cache), "max_spots": max_spots,
                "planned_losses": losses, "planned_ot": candidates}
    write_json(out / "protocol.json", metadata)
    val = {}
    training = {}
    for loss, weights in losses.items():
        for seed in seeds:
            key = f"{loss}/seed-{seed}"
            fit = out / "fits" / key
            print(f"Validation fit {key}", flush=True)
            training[key] = _fit(cache, _settings(config, seed, weights), device, max_spots, fit)
            scores = _query(cache, "validation", fit / "checkpoint.pt", device, max_spots,
                            out / "validation" / key, candidates)
            for name, score in scores.items():
                val.setdefault((loss, name), []).append(score["mae"])
    leaderboard = sorted(
        ({"loss": loss, "ot": method, "mean_mae": float(np.mean(values)), "values": values}
         for (loss, method), values in val.items()), key=lambda row: row["mean_mae"]
    )
    selected = leaderboard[0]
    loss = selected["loss"]
    ot_name = selected["ot"]
    frozen_ot = candidates[ot_name]
    conditions = {
        "hybrid_xyz": ("hybrid", "3d_xyz"),
        "shared_mlp": ("shared_mlp", "3d_xyz"),
        "independent": ("independent", "3d_xyz"),
        "hybrid_xy": ("hybrid", "2d_xy"),
        "hybrid_z_shuffle": ("hybrid", "z_shuffle"),
        "hybrid_same_layer": ("hybrid", "same_layer_only"),
    }
    frozen = {"selection_metric": "mean validation MAE over seeds", "leaderboard": leaderboard,
              "loss": loss, "weights": losses[loss], "ot_name": ot_name,
              "ot_config": frozen_ot, "conditions": conditions, "seeds": seeds,
              "z_flatten_equivalent_to": "hybrid_xy"}
    write_json(out / "frozen_protocol.json", frozen)
    write_json(out / "frozen_ot.json", frozen_ot)
    fits = {}
    for condition, (architecture, mode) in conditions.items():
        fits[condition] = {}
        for seed in seeds:
            key = f"{condition}/seed-{seed}"
            if condition == "hybrid_xyz":
                fit = out / "fits" / f"{loss}/seed-{seed}"
                training[key] = training[f"{loss}/seed-{seed}"]
            else:
                print(f"Comparison fit {key}", flush=True)
                fit = out / "fits" / key
                setup = _settings(config, seed, losses[loss], architecture, mode)
                training[key] = _fit(cache, setup, device, max_spots, fit)
            fits[condition][seed] = fit

    results = {}
    test_root = out / "test"
    for condition, by_seed in fits.items():
        results[condition] = {}
        for seed, fit in by_seed.items():
            key = f"{condition}/seed-{seed}"
            print(f"Frozen test {key}", flush=True)
            rows = _query(cache, "test", fit / "checkpoint.pt", device, max_spots,
                          test_root / key, {ot_name: frozen_ot})
            results[condition][seed] = rows[ot_name]

    baseline_out = test_root / "expression_nnls"
    baseline_out.mkdir()
    from .data import load_inputs
    from .engine import load_reference

    spot = load_inputs(cache, "test", max_spots)
    reference = load_reference(cache)
    baseline = expression_nnls(spot, reference, config["data"]["count_scale"])
    save_predictions(baseline_out / "prediction.npz", {"spot": spot, "reference": reference}, baseline)
    results["expression_nnls"] = {"deterministic": evaluate_file(
        cache, "test", baseline_out / "prediction.npz", baseline_out)}
    summary = _summarize_conditions(results)
    summary["training"] = training
    summary["spatial_gain"] = _spatial_gain(results)
    write_json(out / "experiment_summary.json", summary)
    _plots({name: by_seed[seeds[0]] for name, by_seed in fits.items()}, test_root, out, seeds[0], reference["types"])


def run_scales(cache, config, config_path, device, out, retry_batch_size, max_spots, query_cache=None):
    epochs = config["experiment"]["scale_epochs"]
    manifest = read_json(cache / "manifest.json")
    training_count = manifest["splits"]["train"]["spots"]
    validation_count = manifest["splits"]["validation"]["spots"]
    caps = (max_spots,) if max_spots else config["experiment"]["scales"]
    grid = sorted(set(min(cap, training_count) if cap else training_count for cap in caps))
    records = []
    sensitivity = []
    queries = []
    query_manifest = read_json(query_cache / "manifest.json") if query_cache is not None else None

    def save_summary():
        write_json(out / "scale_summary.json", {"preparation": manifest["phases"], "runs": records,
                   "training_sensitivity": sensitivity,
                   "training_spots_available": training_count, "validation_spots_available": validation_count,
                   "independent_query_preparation": query_manifest["phases"] if query_manifest else None,
                   "independent_query_runs": queries,
                   "independent_query_spots_available": query_manifest["splits"]["test"]["spots"]
                   if query_manifest else None})

    def run_child(command, log_path):
        with log_path.open("w") as log:
            try:
                return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False,
                                      timeout=3600).returncode
            except subprocess.TimeoutExpired:
                log.write("\nStopped after a 3600-second stage budget.\n")
                return 124

    # The training sweep keeps an independent unchanged validation holdout.
    def execute(cap, split, batch=None, hidden=None, neighbors=None, intervention=False):
        tag = f"{split}-{cap}"
        for label, value in (("batch", batch), ("hidden", hidden), ("neighbors", neighbors)):
            if value is not None:
                tag += f"-{label}-{value}"
        path = out / tag
        command = [sys.executable, "-m", "starmap_baseline.cli", "run", "--cache", str(cache),
                   "--config", str(config_path), "--out", str(path), "--device", str(device),
                   "--max-spots", str(cap), "--max-query-spots", "0", "--epochs", str(epochs), "--split", split]
        if batch is not None:
            command += ["--batch-size", str(batch), "--inference-batch-size", str(batch)]
        if hidden is not None:
            command += ["--hidden-dim", str(hidden)]
        if neighbors is not None:
            command += ["--neighbors", str(neighbors)]
        print(f"Scale {tag}", flush=True)
        returncode = run_child(command, out / f"{tag}.log")
        result_file = path / "run.json"
        row = read_json(result_file) if result_file.exists() else {"status": "failed", "phases": {},
                                                                  "failure": "See subprocess log."}
        row.update(cap=cap, split=split, attempted_batch_size=batch, returncode=returncode,
                   output=str(path))
        (sensitivity if intervention else records).append(row)
        save_summary()
        return row

    for size in grid:
        row = execute(size, "validation")
        if row["status"] != "ok":
            if retry_batch_size and size > retry_batch_size:
                execute(size, "validation", retry_batch_size)
            break
    best = next((row for row in reversed(records) if row["status"] == "ok"), None)
    if best is not None:
        write_json(out / "best_training_run.json", best)
        if not max_spots and all(row["status"] == "ok" for row in records):
            if retry_batch_size and best["cap"] > retry_batch_size:
                execute(best["cap"], "validation", batch=retry_batch_size, intervention=True)
            if config["model"]["hidden_dim"] > 1:
                execute(best["cap"], "validation", hidden=config["model"]["hidden_dim"] // 2, intervention=True)
            if config["graph"]["num_neighbors"] > 1:
                execute(best["cap"], "validation", neighbors=config["graph"]["num_neighbors"] // 2,
                        intervention=True)
    if best is None or query_manifest is None:
        return

    count = query_manifest["splits"]["test"]["spots"]
    inference_grid = sorted(set(min(cap, count) if cap else count for cap in caps))
    for size in inference_grid:
        tag = f"query-{size}"
        path = out / tag
        command = [sys.executable, "-m", "starmap_baseline.cli", "infer",
                   "--cache", str(query_cache), "--checkpoint", str(Path(best["output"]) / "checkpoint.pt"),
                   "--device", str(device), "--split", "test", "--max-spots", str(size), "--out", str(path)]
        print(f"Scale {tag}", flush=True)
        returncode = run_child(command, out / f"{tag}.log")
        result_file = path / "inference.json"
        row = read_json(result_file) if result_file.exists() else {"phases": {}, "failure": "See subprocess log."}
        row.update(cap=size, returncode=returncode, output=str(path), status="ok" if returncode == 0 else "failed")
        queries.append(row)
        save_summary()
        if returncode:
            break
