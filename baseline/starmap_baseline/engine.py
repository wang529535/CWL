"""Fit the encoder, freeze it and infer proportions without accessing evaluation targets."""

from __future__ import annotations

import csv
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from .data import load_inputs, normalize
from .graph import build_graph, sample_pairs
from .model import DeconvolutionEncoder, context, gradient_routing
from .ot import sinkhorn
from .runtime import Measurements, sha256_file, write_json


def make_device(name: str) -> torch.device:
    device = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else
                          "cpu" if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Device must be cpu, cuda or auto.")
    return device


def runtime_setup(config: dict):
    torch.set_num_threads(config["training"]["threads"])
    torch.set_float32_matmul_precision("highest")


def expression_tensor(counts, scale):
    return torch.from_numpy(np.log1p(normalize(counts, scale)))


def load_reference(cache):
    with np.load(cache / "inputs" / "reference.npz") as stored:
        return {k: stored[k] for k in ("counts", "types", "genes", "sizes")}


def train(cache: Path, config: dict, device, out: Path, max_spots: int, measurements: Measurements,
          profile_training=False, *, reuse_full_context=True):
    train_config = config["training"]
    seed = train_config["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    with measurements.phase("load_train_inputs"):
        spot = load_inputs(cache, "train", max_spots)
        reference = load_reference(cache)
        if not np.array_equal(spot["genes"], reference["genes"]):
            raise ValueError("Spot and reference gene order differs.")
        scale = config["data"]["count_scale"]
        expression = expression_tensor(spot["counts"], scale)
        reference_expr = expression_tensor(reference["counts"], scale).to(device)
    with measurements.phase("build_train_graph"):
        graph = build_graph(spot["xyz"], config["graph"], seed)
    adjacency = graph.mean if config["model"]["architecture"] != "shared_mlp" else None
    model = DeconvolutionEncoder(expression.shape[1], config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["learning_rate"])
    batch_size = train_config["batch_size"] or len(expression)
    rows = np.arange(len(expression))
    if train_config["epochs"] < 1 or batch_size < 1:
        raise ValueError("Epochs and effective batch size must be positive.")
    history, routing = [], {}
    event_groups = {}
    full_context = None
    if reuse_full_context and batch_size >= len(rows):
        with measurements.phase("prepare_full_graph_context"):
            full_context = context(expression, rows, adjacency, device)

    @contextmanager
    def profiled_zone(name):
        with torch.profiler.record_function(name):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                stream = torch.cuda.current_stream(device)
                start.record(stream)
                yield
                stop.record(stream)
                event_groups.setdefault(name, []).append((start, stop))
            else:
                yield

    def fit_epoch(epoch: int, log: SummaryWriter, zone=nullcontext):
        order = rng.permutation(rows) if batch_size < len(rows) else rows
        totals = np.zeros(5)
        for core in np.array_split(order, (len(order) + batch_size - 1) // batch_size):
            with zone("sample_pairs_and_prepare_sparse_context"):
                src, dst, labels, distances = sample_pairs(graph, core, train_config, rng)
                if full_context is None:
                    targets = np.unique(np.concatenate((core, src, dst)))
                    value, lookup, adj = context(expression, targets, adjacency, device)
                    input_core = expression[torch.as_tensor(core)].to(device)
                else:
                    targets = rows
                    value, lookup, adj = full_context
                    input_core = value
            z = model.encode_spot(value, lookup, adj, zone)
            with zone("reference_expression_mlp"):
                z_ref = model.encode_reference(reference_expr)
            with zone("shared_decoder_and_sampled_losses"):
                to_tensor = lambda values: torch.as_tensor(values, device=device)
                result = model.loss(z, z_ref, to_tensor(np.searchsorted(targets, core)),
                                    {"left": to_tensor(np.searchsorted(targets, src)),
                                     "right": to_tensor(np.searchsorted(targets, dst)),
                                     "labels": to_tensor(labels), "distances": to_tensor(distances),
                                     "input_core": input_core,
                                     "input_ref": reference_expr}, train_config)
            if epoch == 0 and not routing:
                routing.update(gradient_routing(model, result["spot"], result["reference"]))
            optimizer.zero_grad(set_to_none=True)
            with zone("loss_backward"):
                result["total"].backward()
            with zone("optimizer_step"):
                optimizer.step()
            totals += len(core) * torch.stack(tuple(result.values())).detach().cpu().numpy()
        means = dict(zip(result, (totals / len(expression)).tolist(), strict=True))
        if not np.isfinite(list(means.values())).all():
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}.")
        history.append({"epoch": epoch + 1, **means})
        for name, value in means.items():
            log.add_scalar(f"train/{name}", value, epoch + 1)

    out.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(str(out / "tensorboard")) as log:
        with measurements.phase("train_warmup_epoch"):
            fit_epoch(0, log)
        with measurements.phase("train_remaining_epochs"):
            normal_epochs = train_config["epochs"] - int(profile_training and train_config["epochs"] > 1)
            for epoch in range(1, normal_epochs):
                fit_epoch(epoch, log)
        if normal_epochs < train_config["epochs"]:
            with measurements.phase("train_profiled_epoch"):
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
                ) as profile:
                    fit_epoch(normal_epochs, log, profiled_zone)
            (out / "training_profile.txt").write_text(
                profile.key_averages().table(sort_by="cpu_time_total", row_limit=80))
            if event_groups:
                write_json(out / "training_cuda_events.json",
                           {name: sum(start.elapsed_time(stop) for start, stop in events)
                            for name, events in event_groups.items()})

    with measurements.phase("write_checkpoint"):
        torch.save({"state": model.state_dict(), "config": config,
                    "genes": spot["genes"].tolist(), "types": reference["types"].tolist(),
                    "data_key": cache.name,
                    "reference_sha256": sha256_file(cache / "inputs" / "reference.npz")}, out / "checkpoint.pt")
        with (out / "losses.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, history[0])
            writer.writeheader()
            writer.writerows(history)
    stats = {"graph": graph.stats, "parameter_count": sum(p.numel() for p in model.parameters()),
             "gradient_norms": routing, "first_epoch": history[0], "last_epoch": history[-1],
             "max_effective_batch_size": min(batch_size, len(expression)),
             "spot_input": {"mean": float(expression.mean()), "sd": float(expression.std())},
             "reference_input": {"mean": float(reference_expr.mean()), "sd": float(reference_expr.std())}}
    write_json(out / "training.json", stats)
    return stats


def load_checkpoint(path: Path, device):
    payload = torch.load(path, map_location=device, weights_only=True)
    config = payload["config"]
    model = DeconvolutionEncoder(len(payload["genes"]), config["model"]).to(device)
    model.load_state_dict(payload["state"])
    return model.eval().requires_grad_(False), payload


def _summary(tensor):
    flat = tensor.flatten().detach().to(dtype=torch.float32, device="cpu")
    return {"mean": float(flat.mean()), "sd": float(flat.std(unbiased=False)),
            "quantiles": torch.quantile(flat, torch.tensor([0., .05, .5, .95, 1.])).tolist()}


@torch.inference_mode()
def encode(cache, split, checkpoint, device, max_spots, measurements, batch_size=None, *, diagnostics=True):
    with measurements.phase("load_query_inputs"):
        model, payload = load_checkpoint(checkpoint, device)
        config = payload["config"]
        spot = load_inputs(cache, split, max_spots)
        reference = load_reference(cache)
        if (not np.array_equal(spot["genes"], payload["genes"]) or
                not np.array_equal(reference["genes"], payload["genes"]) or
                not np.array_equal(reference["types"], payload["types"])):
            raise ValueError("Checkpoint and query gene or type dictionaries differ.")
        expected_reference = payload.get("reference_sha256")
        if expected_reference and expected_reference != sha256_file(cache / "inputs" / "reference.npz"):
            raise ValueError("Query reference differs from the checkpoint's frozen reference.")
        scale = config["data"]["count_scale"]
        expression = expression_tensor(spot["counts"], scale)
        reference_expr = expression_tensor(reference["counts"], scale).to(device)
    with measurements.phase("build_query_graph"):
        graph = build_graph(spot["xyz"], config["graph"], config["training"]["seed"])
    with measurements.phase("encode_query"):
        n = len(expression)
        step = batch_size if batch_size is not None else config["training"]["batch_size"]
        step = step or n
        if step < 1:
            raise ValueError("Inference batch size must be positive or zero for the full graph.")
        encoded = []
        squared_error = expression.new_zeros((), device=device)
        for start in range(0, n, step):
            targets = np.arange(start, min(start + step, n))
            adj = graph.mean if model.spatial is not None else None
            values, lookup, sparse_graph = context(expression, targets, adj, device)
            result = model.encode_spot(values, lookup, sparse_graph)
            if diagnostics:
                squared_error += F.mse_loss(model.decoder(result), expression[start:start + len(targets)].to(device),
                                            reduction="sum")
            encoded.append(result)
        z = torch.cat(encoded)
        ref_z = model.encode_reference(reference_expr)
        cost = (1 - F.normalize(z) @ F.normalize(ref_z).T).clamp(0, 2)
    if not diagnostics:
        return {"cost": cost, "spot": spot, "reference": reference, "graph": graph.stats,
                "embedding": {}, "config": config}
    with measurements.phase("embedding_diagnostics"):
        sampled = torch.linspace(0, n - 1, min(256, n), device=device).long()
        ref_unit = F.normalize(ref_z)
        spot_unit = F.normalize(z[sampled])
        spot_similarity = spot_unit @ spot_unit.T
        upper = torch.triu_indices(len(sampled), len(sampled), 1, device=device)
        cost_limit = 2**24
        cost_summary = cost if cost.numel() <= cost_limit else cost[
            torch.linspace(0, n - 1, min(n, cost_limit // cost.shape[1]), device=device).long()]
        embedding = {
            "spot_reconstruction_mse": float(squared_error / expression.numel()),
            "reference_reconstruction_mse": float(F.mse_loss(model.decoder(ref_z), reference_expr)),
            "spot_embedding_norm": _summary(z.norm(dim=1)), "reference_embedding_norm": _summary(ref_z.norm(dim=1)),
            "spot_embedding_feature_sd": _summary(z.std(dim=0, unbiased=False)),
            "reference_embedding_feature_sd": _summary(ref_z.std(dim=0, unbiased=False)),
            "spot_pair_cosine_sample": _summary(spot_similarity[upper[0], upper[1]]) if len(sampled) > 1 else None,
            "reference_cosine_matrix": (ref_unit @ ref_unit.T).cpu().tolist(),
            "spot_reference_cosine": _summary(1 - cost_summary), "ot_cost": _summary(cost_summary),
            "ot_cost_summary_spots": len(cost_summary),
        }
    return {"cost": cost, "spot": spot, "reference": reference, "graph": graph.stats,
            "embedding": embedding, "preview_cost": cost[sampled].cpu().numpy(), "config": config}


def solve(encoded, config, measurements):
    with measurements.phase("sinkhorn"):
        cost, ref, spot = encoded["cost"], encoded["reference"], encoded["spot"]
        if config["a"] == "uniform":
            a = cost.new_ones(len(cost))
        elif config["a"] == "library_size":
            a = torch.as_tensor(spot["counts"].sum(axis=1), device=cost.device)
        else:
            raise ValueError(f"Unknown spot marginal {config['a']!r}.")
        if config["b"] == "uniform":
            b = cost.new_ones(len(ref["types"]))
        elif config["b"] == "reference_frequency":
            b = torch.as_tensor(ref["sizes"], device=cost.device, dtype=cost.dtype)
        else:
            raise ValueError(f"Unknown reference marginal {config['b']!r}.")
        prediction, diag = sinkhorn(cost, a, b, config)
        result = prediction.cpu().numpy()
        diag["prediction_type_mean"] = result.mean(axis=0).tolist()
        diag["prediction_type_sd"] = result.std(axis=0).tolist()
    return result, diag


def expression_nnls(spot, ref, scale):
    query = normalize(spot["counts"], scale)
    profiles = normalize(ref["counts"], scale).T.astype(np.float64)
    proportions = np.stack([nnls(profiles, row)[0] for row in query])
    totals = proportions.sum(axis=1, keepdims=True)
    proportions = np.divide(proportions, totals, out=np.full_like(proportions, 1 / len(ref["types"])),
                            where=totals > 0)
    return proportions.astype(np.float32)


def save_predictions(path, encoded, proportions):
    np.savez(path, proportions=proportions, spot_ids=encoded["spot"]["spot_ids"],
             types=encoded["reference"]["types"], xyz=encoded["spot"]["xyz"])
