"""Controlled spot and graph comparisons, plus a labeled resource-only scale stress test."""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy import sparse

from .data import files_for, load_inputs, prepare, read_tables
from .engine import encode, expression_nnls, load_checkpoint, load_reference, solve, train
from .graph import build_graph
from .proportions import expression_quadratic, fit_proportions, prepare_laplacian
from .runtime import Measurements, environment, read_json, write_json

MODES = {"2d": "2d_within_slice", "3d": "3d_adjacent_slices", "shuffle": "slice_shuffle"}
LAYOUTS = {"fixed10": {}, "thin25": {"group_depth_um": 25.0}, "thin50": {"group_depth_um": 50.0},
           "visium": {"spot_layout": "visium", "sparse_counts": True}}
STRENGTHS = (.001, .005, .02, .08)
STEPS = 240
CHUNK_SIZE = 4096


def aligned_truth(cache, split, spot, types):
    with np.load(cache / "targets" / f"{split}.npz") as target:
        if (not np.array_equal(spot["spot_ids"], target["spot_ids"])
                or not np.array_equal(types, target["types"])):
            raise ValueError("Prediction spot or type order differs from target order.")
        return target["proportions"]


def scores(value, truth, block):
    errors = np.abs(value - truth)
    per_spot = errors.mean(axis=1)
    mixed = (truth > 0).sum(axis=1) > 1
    return {"mae": float(errors.mean()), "rmse": float(np.sqrt(np.square(errors).mean())),
            "mixed_mae": float(per_spot[mixed].mean()) if mixed.any() else None,
            "single_mae": float(per_spot[~mixed].mean()) if (~mixed).any() else None,
            "count": len(truth), "mixed_spots": int(mixed.sum()), "by_type_mae": errors.mean(0).tolist(),
            "block_error_sums": np.bincount(block, weights=per_spot).tolist(),
            "block_sizes": np.bincount(block).tolist()}


def paired_interval(xy, xyz):
    sizes = np.asarray(xy["block_sizes"])
    delta = np.asarray(xy["block_error_sums"]) - xyz["block_error_sums"]
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(sizes), size=(2000, len(sizes)))
    boot = delta[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"mae_2d_minus_3d": float(delta.sum() / sizes.sum()),
            "block_bootstrap_95": np.quantile(boot, [.025, .975]).tolist(),
            "xy_blocks": len(sizes)}


def graph_choices(xyz, base, seed):
    graph = build_graph(xyz, base, seed)
    # Define the cutoff from training coordinates alone and apply the same value on test.
    length = graph.stats["edge_length_um_quantiles"]
    cutoff = float(length[-1]) if length else 150.0
    return {"k12": base, "k6": {**base, "num_neighbors": 6},
            "radius": {**base, "radius_um": cutoff}, "half_z": {**base, "z_weight": .5}}


def load_split(cache, split, device):
    spot = load_inputs(cache, split, sparse_counts=True)
    reference = load_reference(cache)
    if not np.array_equal(spot["genes"], reference["genes"]):
        raise ValueError("Reference and query genes differ.")
    quadratic = expression_quadratic(spot.pop("counts"), reference["counts"], CHUNK_SIZE, device)
    _, block = np.unique(np.floor(spot["xyz"][:, :2] / 500), axis=0, return_inverse=True)
    return spot, reference, quadratic, block


def score_graph(spot, truth, quadratic, blocks, graph_config, mode, seed, strengths, device):
    config = {**graph_config, "mode": MODES[mode]}
    graph = build_graph(spot["xyz"], config, seed)
    laplacian = prepare_laplacian(graph.adjacency, device)
    degree = np.diff(graph.adjacency.indptr)
    eligible = degree > 0
    if eligible.any():
        average = (graph.adjacency @ truth)[eligible] / degree[eligible, None]
        oracle = float(np.abs(truth[eligible] - average).mean())
    else:
        oracle = None
    result = {}
    for strength in strengths:
        p, convergence = fit_proportions(*quadratic, laplacian, strength, STEPS)
        result[str(strength)] = {**scores(p.cpu().numpy(), truth, blocks), "solver": convergence}
    return {"graph": graph.stats, "neighbor_truth_mae_nonisolated": oracle, "results": result}


def run_spatial_experiments(existing_cache, config, device, out):
    seed = config["training"]["seed"]
    data = {**config["data"], "spot_layout": "fixed_cells", "group_depth_um": 0.0, "sparse_counts": False}
    base_graph = {**config["graph"], "mode": "3d_adjacent_slices", "radius_um": 0.0,
                  "num_neighbors": 12, "z_weight": 1.0, "layer_um": 10.0}
    metadata = {"environment": environment(device), "strengths": STRENGTHS, "steps": STEPS,
                "seed": seed, "layout_options": LAYOUTS, "base_graph": base_graph}
    write_json(out / "protocol.json", metadata)
    frozen, manifests, selection = {}, {}, {}
    prepared = {}
    for name, options in LAYOUTS.items():
        main = existing_cache if name == "fixed10" else prepare({**data, **options}, Measurements())
        repeat = prepare({**data, **options, "sample": "replicate"}, Measurements(), main)
        manifests[name] = {"main": read_json(main / "manifest.json"),
                           "replicate": read_json(repeat / "manifest.json"),
                           "caches": [str(main), str(repeat)]}
        prepared[name] = main, repeat
        print(f"Validation on {name}", flush=True)
        train_xyz = load_inputs(main, "train", sparse_counts=True)["xyz"]
        choices = graph_choices(train_xyz, base_graph, seed)
        spot, ref, q, blocks = load_split(main, "validation", device)
        truth = aligned_truth(main, "validation", spot, ref["types"])
        direct, fit = fit_proportions(*q, None, 0.0, STEPS)
        validation = {"direct": {**scores(direct.cpu().numpy(), truth, blocks), "solver": fit}, "graphs": {}}
        leaderboard = []
        for graph_name, spec in choices.items():
            pair = {mode: score_graph(spot, truth, q, blocks, spec, mode, seed, STRENGTHS, device)
                    for mode in ("2d", "3d")}
            validation["graphs"][graph_name] = pair
            for strength in STRENGTHS:
                mean = np.mean([x["results"][str(strength)]["mae"] for x in pair.values()])
                leaderboard.append((float(mean), graph_name, strength))
        best_mean, best_graph, strength = min(leaderboard)
        selection[name] = {"graph": best_graph, "strength": strength, "settings": choices[best_graph],
                           "validation_spatial_mean_mae": best_mean, "leaderboard": sorted(leaderboard)}
        write_json(out / f"{name}_validation.json", validation)
    write_json(out / "frozen_selection.json", selection)
    write_json(out / "layouts.json", manifests)

    for name, (main, repeat) in prepared.items():
        print(f"Frozen test on {name}", flush=True)
        frozen[name] = {}
        chosen = selection[name]
        strength = chosen["strength"]
        for label, cache in (("main", main), ("replicate", repeat)):
            spot, ref, q, blocks = load_split(cache, "test", device)
            truth = aligned_truth(cache, "test", spot, ref["types"])
            direct, fit = fit_proportions(*q, None, 0, STEPS)
            dense = load_inputs(cache, "test")
            nnls = expression_nnls(dense, ref, config["data"]["count_scale"])
            del dense
            row = {"direct": {**scores(direct.cpu().numpy(), truth, blocks), "solver": fit},
                   "nnls": scores(nnls, truth, blocks), "graphs": {}}
            for variant, graph_config in (("k12", base_graph), ("selected", chosen["settings"])):
                result = {mode: score_graph(spot, truth, q, blocks, graph_config, mode, seed,
                                            [strength], device) for mode in MODES}
                row["graphs"][variant] = {"modes": result, "paired": paired_interval(
                    result["2d"]["results"][str(strength)], result["3d"]["results"][str(strength)])}
            frozen[name][label] = row
        write_json(out / "test_summary.json", frozen)

    neural = {}
    for name in ("fixed10", "visium"):
        main, repeat = prepared[name]
        neural[name] = []
        for seed in config["experiment"]["seeds"]:
            for mode in MODES:
                print(f"Neural comparison {name} {mode} seed {seed}", flush=True)
                setup = copy.deepcopy(config)
                setup["training"].update(seed=seed, local_weight=0., spatial_weight=0.)
                setup["graph"] = {**selection[name]["settings"], "mode": MODES[mode]}
                path = out / "neural" / name / f"{mode}-{seed}"
                tr = Measurements(device)
                train(main, setup, device, path, 0, tr)
                trial = {"seed": seed, "mode": mode, "training_phases": tr.phases}
                for label, cache in (("main", main), ("replicate", repeat)):
                    measure = Measurements(device)
                    encoded = encode(cache, "test", path / "checkpoint.pt", device, 0, measure, diagnostics=False)
                    prediction, ot = solve(encoded, setup["ot"], measure)
                    spot = encoded["spot"]
                    truth = aligned_truth(cache, "test", spot, encoded["reference"]["types"])
                    _, blocks = np.unique(np.floor(spot["xyz"][:, :2] / 500), axis=0, return_inverse=True)
                    trial[label] = {**scores(prediction, truth, blocks), "ot": ot, "phases": measure.phases}
                neural[name].append(trial)
                write_json(out / "neural_summary.json", neural)
