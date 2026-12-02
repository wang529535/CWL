"""Stable command-line entry points for preparation, fitting, inference and experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config
from .data import prepare
from .runtime import Measurements, write_json


def result_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    return path


def full_run(cache, config, device, out, max_spots, infer_split="validation", inference_batch_size=None,
             max_query_spots=None, profile_training=False):
    from .engine import encode, save_predictions, solve, train
    from .evaluation import evaluate_file
    from .runtime import environment

    measurements = Measurements(device)
    details = {"config": config, "cache": str(cache), "max_spots": max_spots,
               "inference_split": infer_split, "environment": environment(device)}
    try:
        details["training"] = train(cache, config, device, out, max_spots, measurements, profile_training)
        query_limit = max_spots if max_query_spots is None else max_query_spots
        encoded = encode(cache, infer_split, out / "checkpoint.pt", device, query_limit, measurements,
                         batch_size=inference_batch_size)
        prediction, details["ot"] = solve(encoded, config["ot"], measurements)
        details["query_graph"] = encoded["graph"]
        details["query_embedding"] = encoded["embedding"]
        with measurements.phase("write_prediction"):
            save_predictions(out / "prediction.npz", encoded, prediction)
        with measurements.phase("evaluation"):
            stats = evaluate_file(cache, infer_split, out / "prediction.npz", out / "evaluation")
        details["scores"] = {key: stats[key] for key in ("mae", "rmse", "mean_total_variation")}
        details["status"] = "ok"
    except Exception as exc:
        details["status"] = "failed"
        details["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        details["phases"] = measurements.phases
        write_json(out / "run.json", details)
    return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Prepare input, provenance and separate evaluation caches.")
    prep.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    prep.add_argument("--sample", choices=("main", "replicate"))
    prep.add_argument("--reference-cache", type=Path)
    prep.add_argument("--max-cells", type=int)
    check = commands.add_parser("check-device", help="Run sparse forward and backward on the selected device.")
    check.add_argument("--device", default="auto")
    for command in ("train", "run", "infer", "experiments", "scale", "fit-proportions", "spatial-experiments"):
        sub = commands.add_parser(command)
        sub.add_argument("--device", default="auto")
        sub.add_argument("--out", type=Path, required=True)
        if command != "spatial-experiments":
            sub.add_argument("--max-spots", type=int, default=0)
        sub.add_argument("--cache", type=Path, required=True)
        if command != "infer":
            sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if command in ("run", "infer"):
            sub.add_argument("--split", choices=("validation", "test"), default="validation")
            sub.add_argument("--inference-batch-size", type=int)
        if command in ("train", "run"):
            sub.add_argument("--epochs", type=int)
            sub.add_argument("--batch-size", type=int)
            sub.add_argument("--hidden-dim", type=int)
            sub.add_argument("--neighbors", type=int)
            sub.add_argument("--profile-training", action="store_true")
        if command == "run":
            sub.add_argument("--max-query-spots", type=int)
        if command == "infer":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--frozen-ot", type=Path)
            sub.add_argument("--prediction-only", action="store_true")
        if command == "fit-proportions":
            sub.add_argument("--split", choices=("validation", "test"), default="test")
            sub.add_argument("--strength", type=float, default=0.0)
            sub.add_argument("--steps", type=int, default=240)
            sub.add_argument("--chunk-size", type=int, default=4096)
        if command == "spatial-experiments":
            sub.add_argument("--scale-only", action="store_true")
        if command == "scale":
            sub.add_argument("--rerun-batch-size", type=int, default=512)
            sub.add_argument("--query-cache", type=Path)

    score = commands.add_parser("evaluate")
    score.add_argument("--cache", type=Path, required=True)
    score.add_argument("--split", choices=("validation", "test"), required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, "max_spots", 0) < 0:
        parser.error("--max-spots must be nonnegative")

    if args.command == "prepare":
        config = load_config(args.config)["data"]
        if args.sample is not None:
            config["sample"] = args.sample
        if args.max_cells is not None:
            if args.max_cells < 0:
                parser.error("--max-cells must be nonnegative")
            config["max_cells"] = args.max_cells
        print(prepare(config, Measurements(), args.reference_cache))
        return
    if args.command == "evaluate":
        from .evaluation import evaluate_file

        stats = evaluate_file(args.cache, args.split, args.predictions, result_directory(args.out))
        print(f"MAE {stats['mae']:.6f} | RMSE {stats['rmse']:.6f}")
        return

    import torch

    from .engine import encode, make_device, runtime_setup, save_predictions, solve
    from .runtime import environment, read_json

    device = make_device(args.device)
    if args.command == "check-device":
        weights = torch.randn(2, 3, device=device, requires_grad=True)
        adjacency = torch.eye(2, device=device).to_sparse()
        torch.sparse.mm(adjacency, weights).square().sum().backward()
        torch.testing.assert_close(weights.grad, 2 * weights)
        print(environment(device))
        return

    out = result_directory(args.out)
    measurements = Measurements(device)
    if args.command == "infer":
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        runtime_setup(payload["config"])
        encoded = encode(args.cache, args.split, args.checkpoint, device, args.max_spots,
                         measurements, batch_size=args.inference_batch_size, diagnostics=not args.prediction_only)
        ot_config = read_json(args.frozen_ot) if args.frozen_ot else encoded["config"]["ot"]
        prediction, diag = solve(encoded, ot_config, measurements)
        save_predictions(out / "prediction.npz", encoded, prediction)
        write_json(out / "inference.json", {"graph": encoded["graph"], "embedding": encoded["embedding"],
                   "ot": diag, "phases": measurements.phases, "ot_config": ot_config,
                   "environment": environment(device), "cache": str(args.cache), "split": args.split})
        return

    config = load_config(args.config)
    runtime_setup(config)
    if args.command == "fit-proportions":
        from .proportions import infer_proportions

        infer_proportions(args.cache, args.split, config["graph"], config["training"]["seed"], args.strength,
                          args.steps, args.chunk_size, device, out, args.max_spots)
        return
    if args.command == "spatial-experiments":
        if args.scale_only:
            from .scale_v2 import run_scale_experiment

            run_scale_experiment(args.cache, config, device, out)
        else:
            from .spatial_experiments import run_spatial_experiments

            run_spatial_experiments(args.cache, config, device, out)
        return
    if args.command in ("train", "run"):
        for key in ("epochs", "batch_size"):
            if getattr(args, key) is not None:
                config["training"][key] = getattr(args, key)
        if args.hidden_dim is not None:
            config["model"]["hidden_dim"] = args.hidden_dim
        if args.neighbors is not None:
            config["graph"]["num_neighbors"] = args.neighbors
        if args.command == "train":
            from .engine import train

            stats = train(args.cache, config, device, out, args.max_spots, measurements, args.profile_training)
            write_json(out / "run.json", {"config": config, "training": stats, "phases": measurements.phases,
                                         "environment": environment(device), "cache": str(args.cache)})
            return
        run = full_run(args.cache, config, device, out, args.max_spots, args.split, args.inference_batch_size,
                       args.max_query_spots, args.profile_training)
        print(run["scores"])
    elif args.command == "experiments":
        from .experiments import run_experiments

        run_experiments(args.cache, config, device, out, args.max_spots)
    else:
        from .experiments import run_scales

        run_scales(args.cache, config, args.config, device, out, args.rerun_batch_size, args.max_spots,
                   args.query_cache)


if __name__ == "__main__":
    main()
