"""Fit sum-to-one fractions with an optional sparse neighborhood penalty."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .data import load_inputs, normalize
from .engine import load_reference, save_predictions
from .graph import build_graph
from .runtime import Measurements, environment, write_json


def project_simplex(values: torch.Tensor) -> torch.Tensor:
    sorted_values = values.sort(dim=1, descending=True).values
    positions = torch.arange(1, values.shape[1] + 1, device=values.device, dtype=values.dtype)
    thresholds = (sorted_values.cumsum(dim=1) - 1) / positions
    active = (sorted_values > thresholds).sum(dim=1, keepdim=True)
    return (values - thresholds.gather(1, active - 1)).clamp_min_(0)


def expression_quadratic(counts, reference, chunk_size, device):
    """Project linear library-normalized expression a chunk at a time."""
    if chunk_size < 1:
        raise ValueError("Expression chunk size must be positive.")
    profiles = normalize(reference, 1.0)
    bound = float(np.linalg.eigvalsh(profiles @ profiles.T).max())
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("Reference profiles must yield a nonzero finite quadratic.")
    # Centering is exact on the simplex and removes the shared expression direction
    # from the step-size bound. Keep the old scaling for comparable graph weights.
    mean_profile = profiles.mean(axis=0)
    centered = profiles - mean_profile
    gram = centered @ centered.T
    scaled = np.ascontiguousarray(centered.T / bound)
    offset = mean_profile @ scaled
    correlations = np.empty((counts.shape[0], profiles.shape[0]), dtype=np.float32)
    for start in range(0, counts.shape[0], chunk_size):
        chunk = counts[start:start + chunk_size]
        totals = np.asarray(chunk.sum(axis=1)).ravel()
        if not np.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError("Spot expression rows must have positive finite totals.")
        correlations[start:start + len(totals)] = (chunk @ scaled) / totals[:, None] - offset
    return (torch.as_tensor(gram / bound, device=device),
            torch.as_tensor(correlations, device=device))


def prepare_laplacian(adjacency, device):
    """Keep the graph symmetric so the regularizer is a convex quadratic."""
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float32)
    mean_degree = max(float(degree.mean()), 1.0)
    matrix = torch.sparse_csr_tensor(
        torch.as_tensor(adjacency.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(adjacency.indices, dtype=torch.int32, device=device),
        torch.as_tensor(adjacency.data / mean_degree, device=device),
        size=adjacency.shape, device=device,
    )
    return matrix, torch.as_tensor(degree / mean_degree, device=device), float(degree.max() / mean_degree)


@torch.inference_mode()
def fit_proportions(gram, correlations, graph, strength, steps, tolerance=1e-5):
    """Accelerated projected gradient on the expression and graph quadratics."""
    if not math.isfinite(strength) or strength < 0 or steps < 1 or tolerance <= 0:
        raise ValueError("Require nonnegative regularization, positive steps and positive tolerance.")
    if strength and graph is None:
        raise ValueError("Spatial regularization requires a graph.")
    expression_bound = max(float(np.linalg.eigvalsh(gram.cpu().numpy()).max()), 1e-12)
    spot = project_simplex(correlations / expression_bound)
    extrapolated = spot
    momentum = 1.0
    inverse_bound = 1 / expression_bound
    if strength:
        adjacency, degree, max_degree = graph
        inverse_bound = 1 / (expression_bound + 2 * strength * max_degree)
    projected_gradient = float("inf")

    def gradient(proportions):
        value = proportions @ gram - correlations
        if strength:
            value += strength * (degree[:, None] * proportions - torch.sparse.mm(adjacency, proportions))
        return value

    for iteration in range(1, steps + 1):
        updated = project_simplex(extrapolated - inverse_bound * gradient(extrapolated))
        if iteration % 20 == 0 or iteration == steps:
            projected = project_simplex(updated - inverse_bound * gradient(updated))
            projected_gradient = float((projected - updated).abs().max() / inverse_bound)
            if projected_gradient <= tolerance:
                spot = updated
                break
        new_momentum = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
        extrapolated = updated + (momentum - 1) / new_momentum * (updated - spot)
        momentum, spot = new_momentum, updated
    spot /= spot.sum(dim=1, keepdim=True)
    return spot, {"iterations": iteration, "converged": projected_gradient <= tolerance,
                  "max_projected_gradient": projected_gradient}


def infer_proportions(cache: Path, split: str, graph_config, seed, strength, steps, chunk_size, device, out,
                      max_spots=0, *, tolerance=1e-5):
    measurements = Measurements(device)
    with measurements.phase("load_counts"):
        spot = load_inputs(cache, split, max_spots, sparse_counts=True)
        reference = load_reference(cache)
        if not np.array_equal(spot["genes"], reference["genes"]):
            raise ValueError("Query and reference gene order differs.")
    with measurements.phase("project_expression"):
        gram, correlations = expression_quadratic(spot.pop("counts"), reference["counts"], chunk_size, device)
    graph, stats = None, None
    if strength:
        with measurements.phase("build_graph"):
            spatial = build_graph(spot["xyz"], graph_config, seed)
            graph = prepare_laplacian(spatial.adjacency, device)
            stats = spatial.stats
            del spatial
    with measurements.phase("solve_proportions"):
        result, diagnostics = fit_proportions(gram, correlations, graph, strength, steps, tolerance)
        prediction = result.cpu().numpy()
    with measurements.phase("write_prediction"):
        save_predictions(out / "prediction.npz", {"spot": spot, "reference": reference}, prediction)
    write_json(out / "inference.json", {"spots": len(prediction), "types": prediction.shape[1], "seed": seed,
              "strength": strength, "max_steps": steps, "tolerance": tolerance, "chunk_size": chunk_size,
              "graph": stats, "solver": diagnostics, "phases": measurements.phases,
              "environment": environment(device)})
