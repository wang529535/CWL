"""Dual-branch expression autoencoder with optional sparse spatial refinement."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F


def expression_mlp(n_genes, hidden_dim, latent_dim):
    return nn.Sequential(nn.Linear(n_genes, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))


class DeconvolutionEncoder(nn.Module):
    def __init__(self, n_genes: int, config: dict):
        super().__init__()
        hidden, latent = config["hidden_dim"], config["latent_dim"]
        architecture = config["architecture"]
        if architecture not in {"shared_mlp", "hybrid", "independent"}:
            raise ValueError(f"Unknown encoder architecture {architecture!r}.")
        self.expression_encoder = expression_mlp(n_genes, hidden, latent)
        self.independent_ref = expression_mlp(n_genes, hidden, latent) if architecture == "independent" else None
        self.spatial = nn.Linear(latent, latent) if architecture != "shared_mlp" else None
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), nn.Linear(hidden, n_genes))
        self.pair_head = nn.Sequential(nn.Linear(latent, latent), nn.GELU(), nn.Linear(latent, 1))
        self.residual_scale = config["residual_scale"]

    def encode_spot(self, expression, targets, adjacency=None, zone=nullcontext):
        with zone("spot_expression_mlp"):
            h = self.expression_encoder(expression)
        if self.spatial is None:
            return h[targets]
        with zone("spot_sparse_gcn"):
            graph_signal = torch.sparse.mm(adjacency, h)
            return h[targets] + self.residual_scale * self.spatial(graph_signal)

    def encode_reference(self, expression):
        encoder = self.independent_ref if self.independent_ref is not None else self.expression_encoder
        return encoder(expression)

    def loss(self, spots, reference, core, pairs, config):
        rec_spot = F.mse_loss(self.decoder(spots[core]), pairs["input_core"])
        rec_ref = F.mse_loss(self.decoder(reference), pairs["input_ref"])
        local = spots.new_zeros(())
        spatial = spots.new_zeros(())
        if len(pairs["left"]):
            a, b = spots[pairs["left"]], spots[pairs["right"]]
            if config["local_weight"]:
                logits = self.pair_head(torch.abs(a - b)).squeeze(-1)
                local = F.binary_cross_entropy_with_logits(logits, pairs["labels"])
            if config["spatial_weight"]:
                latent_distance = ((1.0 - F.cosine_similarity(a, b)) * .5).clamp(0, 1)
                spatial = ((1.0 - latent_distance) * pairs["distances"]).mean()
        total = (rec_spot + config["reference_weight"] * rec_ref +
                 config["local_weight"] * local + config["spatial_weight"] * spatial)
        return {"total": total, "spot": rec_spot, "reference": rec_ref, "local": local, "spatial": spatial}


def context(expression: torch.Tensor, targets: np.ndarray,
            adjacency: sparse.csr_matrix | None, device: torch.device):
    """Serve exact one-hop graph neighborhoods for the requested output rows."""
    if adjacency is None:
        return expression[torch.as_tensor(targets)].to(device), slice(None), None

    all_rows = len(targets) == adjacency.shape[0] and np.array_equal(targets, np.arange(len(targets)))
    rows = adjacency if all_rows else adjacency[targets]
    coo = rows.tocoo()
    halo = np.arange(expression.shape[0]) if all_rows else np.union1d(targets, coo.col)
    col = coo.col if all_rows else np.searchsorted(halo, coo.col)
    matrix = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack((coo.row, col)), dtype=torch.long, device=device),
        torch.as_tensor(coo.data, device=device), (len(targets), len(halo)), device=device,
    ).coalesce()
    if all_rows:
        return expression.to(device), slice(None), matrix
    lookup = torch.as_tensor(np.searchsorted(halo, targets), device=device)
    return expression[torch.as_tensor(halo)].to(device), lookup, matrix


def gradient_routing(model: DeconvolutionEncoder, spot_loss, ref_loss):
    groups = {"expression_encoder": model.expression_encoder, "decoder": model.decoder}
    if model.spatial is not None:
        groups["spot_gcn"] = model.spatial
    if model.independent_ref is not None:
        groups["independent_reference"] = model.independent_ref
    result = {}
    for branch, loss in (("spot", spot_loss), ("reference", ref_loss)):
        result[branch] = {}
        for group, layer in groups.items():
            values = torch.autograd.grad(loss, tuple(layer.parameters()), retain_graph=True, allow_unused=True)
            result[branch][group] = sum(float(x.detach().square().sum()) for x in values if x is not None) ** .5

    expect_ref = "independent_reference" if model.independent_ref is not None else "expression_encoder"
    for branch, requirements in (("spot", ["expression_encoder", "decoder"]),
                                 ("reference", [expect_ref, "decoder"])):
        if branch == "spot" and model.spatial is not None:
            requirements.append("spot_gcn")
        if any(not np.isfinite(result[branch][key]) or result[branch][key] <= 0 for key in requirements):
            raise RuntimeError(f"Missing gradient in {branch} reconstruction: {result[branch]}")
    if result["reference"].get("spot_gcn", 0):
        raise RuntimeError("Reference reconstruction unexpectedly updates the spot GCN.")
    return result
