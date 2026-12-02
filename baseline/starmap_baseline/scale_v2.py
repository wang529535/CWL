"""Compare equivalent neural prediction paths and scale the compact proportion solver."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from .data import files_for, prepare, read_tables
from .engine import encode, solve, train
from .proportions import infer_proportions
from .runtime import Measurements, environment, read_json, write_json


def _time_summary(measured):
    return {"seconds": sum(p["seconds"] for p in measured.values()),
            "gpu_peak_mib": max(p.get("gpu_allocated_mib", 0.0) for p in measured.values()),
            "host_peak_mib": max(p["host_rss_peak_mib"] for p in measured.values())}


def _clear(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _compare_training(config, cache, out, device):
    runs = {}
    for repeat in range(3):
        for cached in (False, True) if repeat % 2 == 0 else (True, False):
            method = "cached" if cached else "original"
            directory = out / "training" / f"{method}-{repeat}"
            directory.mkdir(parents=True)
            phase = Measurements(device)
            stats = train(cache, config, device, directory, 0, phase, reuse_full_context=cached)
            steady = phase.phases["train_remaining_epochs"]["seconds"] / (config["training"]["epochs"] - 1)
            runs.setdefault(method, []).append({"steady_seconds_per_epoch": steady, "phases": phase.phases,
                                                 "last_loss": stats["last_epoch"]["total"]})
    for repeat in range(3):
        a = torch.load(out / "training" / f"original-{repeat}" / "checkpoint.pt",
                       map_location="cpu", weights_only=True)
        b = torch.load(out / "training" / f"cached-{repeat}" / "checkpoint.pt",
                       map_location="cpu", weights_only=True)
        for name, value in a["state"].items():
            torch.testing.assert_close(value, b["state"][name], rtol=1e-5, atol=1e-6)
    write_json(out / "training_comparison.json", runs)
    return out / "training" / "original-0" / "checkpoint.pt"


def _raw_stress_caches(cache, config, out):
    measured = Measurements()
    with measured.phase("read_raw_cells"):
        with np.load(cache / "inputs/reference.npz") as ref:
            genes = ref["genes"]
        blocks = []
        for i, sample in enumerate(("main", "replicate")):
            counts, sample_genes, xyz, _ = read_tables(files_for(Path(config["root"]), sample),
                                                         config["csv_chunk_rows"])
            if not np.array_equal(genes, sample_genes):
                raise ValueError("Stress points must have the checkpoint gene panel.")
            xyz *= config["xyz_scale"]
            xyz[:, 0] += 20000 * i  # Resource-only layout with two disjoint measured point clouds.
            blocks.append((counts.astype(np.float32), xyz))
    main_size = blocks[0][0].shape[0]
    matrix = sparse.vstack([b[0] for b in blocks], format="csr")
    coords = np.concatenate([b[1] for b in blocks])
    del blocks
    cases = {}
    with measured.phase("write_raw_stress_inputs"):
        for size in (50000, 100000, main_size, len(coords)):
            case = out / "raw_stress" / str(size)
            inputs = case / "inputs"
            inputs.mkdir(parents=True)
            (inputs / "reference.npz").write_bytes((cache / "inputs/reference.npz").read_bytes())
            np.savez(inputs / "test.npz", xyz=coords[:size], genes=genes,
                     spot_ids=np.array([f"cell:{i}" for i in range(size)]))
            sparse.save_npz(inputs / "test_counts.npz", matrix[:size])
            cases[size] = case
    write_json(out / "raw_preparation.json", measured.phases)
    return cases


def _neural_prediction(cache, checkpoint, config, device, maximum, diagnostics, batch_size):
    phases = Measurements(device)
    encoded = encode(cache, "test", checkpoint, device, maximum, phases, batch_size, diagnostics=diagnostics)
    prediction, _ = solve(encoded, config["ot"], phases)
    return prediction, {**_time_summary(phases.phases), "phases": phases.phases,
                        "iterations": None, "graph_edges": encoded["graph"]["directed_edges"]}


def run_training_stress(raw_cases, config, device, out):
    rows = []
    for size, case in raw_cases.items():
        inputs = case / "inputs"
        for name in ("test", "test_counts"):
            path = inputs / ("train" + name.removeprefix("test") + ".npz")
            if not path.exists():
                path.hardlink_to(inputs / f"{name}.npz")
        sizes = [0]
        for batch_size in sizes:
            _clear(device)
            name = f"{size}-batch-{batch_size}"
            print(f"Training stress {name}", flush=True)
            target = out / "training_stress" / name
            target.mkdir(parents=True)
            measured = Measurements(device)
            setup = {**config, "training": {**config["training"], "epochs": 3, "batch_size": batch_size}}
            row = {"spots": size, "batch_size": batch_size, "epochs": 3}
            try:
                train(case, setup, device, target, 0, measured)
                row.update(status="ok",
                           seconds_per_epoch=measured.phases["train_remaining_epochs"]["seconds"] / 2)
            except torch.OutOfMemoryError as exc:
                row.update(status="oom", message=str(exc).splitlines()[0])
                if batch_size == 0:
                    sizes.append(16384)
            row.update(_time_summary(measured.phases), phases=measured.phases)
            rows.append(row)
            write_json(out / "training_stress_summary.json", rows)


def run_scale_experiment(cache, config, device, out):
    write_json(out / "protocol.json", {"environment": environment(device), "config": config,
                                      "repeats_real_spots": 3, "repeats_raw_stress": 1,
                                      "stress_note": "Measured cell rows. Performance only, no spot accuracy."})
    checkpoint = _compare_training(config, cache, out, device)
    visium = {**config["data"], "spot_layout": "visium", "sparse_counts": True}
    main = prepare(visium, Measurements())
    replicate = prepare({**visium, "sample": "replicate"}, Measurements(), main)
    n_visium = read_json(replicate / "manifest.json")["splits"]["test"]["spots"]
    raw_cases = _raw_stress_caches(cache, config["data"], out)
    report = []
    for layout, cases, repeats in (
        ("visium_pseudospots", {i: replicate for i in (2000, 10000, n_visium)}, 3),
        ("measured_cells_stress", raw_cases, 1),
    ):
        for size, case in cases.items():
            maximum = size if layout == "visium_pseudospots" else 0
            for repeat in range(repeats):
                print(f"{layout} {size} repeat {repeat + 1}", flush=True)
                row = {"layout": layout, "spots": size, "repeat": repeat, "methods": {}}
                expected = None
                for name, diagnostic, batch_size in (
                    ("original_neural", True, 0),
                    ("prediction_only", False, 0),
                    ("prediction_only_batched", False, 8192),
                ):
                    _clear(device)
                    try:
                        result, info = _neural_prediction(case, checkpoint, config, device, maximum,
                                                          diagnostic, batch_size)
                        if expected is None:
                            expected = result
                        else:
                            np.testing.assert_allclose(result, expected, atol=5e-5, rtol=1e-4)
                        row["methods"][name] = {"status": "ok", **info}
                    except torch.OutOfMemoryError as exc:
                        row["methods"][name] = {"status": "oom", "message": str(exc).splitlines()[0]}
                del expected
                _clear(device)
                target = out / f"compact-{size}-{repeat}"
                target.mkdir()
                infer_proportions(case, "test", config["graph"], config["training"]["seed"], .02, 240, 4096,
                                  device, target, maximum)
                info = read_json(target / "inference.json")
                timed = {key: phase for key, phase in info["phases"].items() if key != "write_prediction"}
                row["methods"]["compact_19class"] = {"status": "ok", **_time_summary(timed),
                                                       "phases": info["phases"], "solver": info["solver"]}
                report.append(row)
                write_json(out / "scale_summary.json", report)
    run_training_stress(raw_cases, config, device, out)
