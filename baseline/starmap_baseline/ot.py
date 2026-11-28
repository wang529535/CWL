"""Type-level log-domain Sinkhorn with a hard spot marginal."""

from __future__ import annotations

import torch


@torch.inference_mode()
def sinkhorn(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, config: dict):
    if cost.shape != (len(a), len(b)) or cost.ndim != 2:
        raise ValueError("Cost and marginal shapes disagree.")
    if not torch.isfinite(cost).all() or not torch.all(a > 0) or not torch.all(b > 0):
        raise ValueError("Sinkhorn needs finite costs and strictly positive marginals.")
    epsilon = config["epsilon"]
    mode = config["mode"]
    if epsilon <= 0 or config["max_iter"] < 1 or config["tolerance"] <= 0:
        raise ValueError("Sinkhorn epsilon, iterations and tolerance must be positive.")
    if mode == "balanced":
        strength = 1.0
    elif mode == "semirelaxed" and config["reference_tau"] > 0:
        tau = config["reference_tau"]
        strength = tau / (tau + epsilon)
    else:
        raise ValueError("Use balanced OT or semirelaxed OT with a positive reference_tau.")

    a = a / a.sum()
    b = b / b.sum()
    log_a, log_b = a.log(), b.log()
    kernel = -cost / epsilon
    v = torch.zeros_like(b)
    fixed_point_error = float("inf")
    for iteration in range(1, config["max_iter"] + 1):
        u = log_a - torch.logsumexp(kernel + v[None, :], dim=1)
        previous = v
        v = strength * (log_b - torch.logsumexp(kernel + u[:, None], dim=0))
        if iteration % 5 == 0 or iteration == config["max_iter"]:
            fixed_point_error = float((v - previous).abs().max())
            if fixed_point_error <= config["tolerance"]:
                break
    proportions = torch.softmax(kernel + v[None, :], dim=1)
    mass = a[:, None] * proportions
    row_error = float((mass.sum(dim=1) - a).abs().max())
    observed = mass.sum(dim=0)
    col_delta = (observed - b).abs()
    if not torch.isfinite(proportions).all():
        raise FloatingPointError("Sinkhorn produced nonfinite proportions.")
    diagnostics = {"mode": mode, "iterations": iteration,
                   "converged": fixed_point_error <= config["tolerance"],
                   "fixed_point_error": fixed_point_error, "spot_marginal_error_max": row_error,
                   "reference_marginal_error_max": float(col_delta.max()),
                   "reference_marginal_error_l1": float(col_delta.sum()),
                   "reference_prior": b.cpu().tolist(), "transport_type_mass": observed.cpu().tolist()}
    return proportions, diagnostics
