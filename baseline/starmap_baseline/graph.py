"""Sparse physical neighborhoods and sampled spatial training pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class SpatialGraph:
    adjacency: sparse.csr_matrix
    mean: sparse.csr_matrix
    geometry: np.ndarray
    stats: dict


def _nearest(geometry, degree, radius):
    n = len(geometry)
    if n <= 1:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    limit = min(degree + 1, n)
    distance, neighbor = cKDTree(geometry).query(geometry, k=limit)
    rows = np.broadcast_to(np.arange(n)[:, None], neighbor.shape)
    keep = (neighbor != rows) & (distance <= radius)
    # Coincident XY projections can displace the self hit from the returned set.
    keep &= np.cumsum(keep, axis=1) <= degree
    return rows[keep], neighbor[keep]


def _slice_neighbors(xyz, layers, degree, radius, adjacent):
    source, destination = [], []
    blocks = {layer: np.flatnonzero(layers == layer) for layer in np.unique(layers)}
    for layer, query in blocks.items():
        eligible = [query]
        if adjacent:
            eligible += [blocks[v] for v in (layer - 1, layer + 1) if v in blocks]
        candidate = np.concatenate(eligible)
        k = min(degree + 1, len(candidate))
        if k < 2:
            continue
        dist, ids = cKDTree(xyz[candidate]).query(xyz[query], k=k)
        rows = np.broadcast_to(query[:, None], ids.shape)
        columns = candidate[ids]
        keep = (rows != columns) & (dist <= radius)
        keep &= np.cumsum(keep, axis=1) <= degree
        source.append(rows[keep])
        destination.append(columns[keep])
    if not source:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(source), np.concatenate(destination)


def build_graph(xyz: np.ndarray, config: dict, seed: int) -> SpatialGraph:
    n = len(xyz)
    if not n or config["num_neighbors"] < 1:
        raise ValueError("Graph construction needs at least one spot and one neighbor.")
    mode = config["mode"]
    geometry = np.array(xyz, dtype=np.float64, copy=True)
    z_weight = config.get("z_weight", 1.0)
    if z_weight <= 0:
        raise ValueError("z_weight must be positive. Use a 2D mode to omit depth.")
    radius = config["radius_um"] or np.inf
    slice_modes = {"2d_within_slice", "3d_adjacent_slices", "slice_shuffle"}
    layers = np.floor(xyz[:, 2] / config["layer_um"]).astype(np.int64)
    if mode in {"2d_xy", "z_flatten"}:
        geometry = geometry[:, :2]
    elif mode == "z_shuffle":
        blocks = np.floor(xyz[:, :2] / config["shuffle_xy_um"]).astype(np.int64)
        _, inverse = np.unique(blocks, axis=0, return_inverse=True)
        rng = np.random.default_rng(seed)
        for block in np.unique(inverse):
            rows = np.flatnonzero(inverse == block)
            geometry[rows, 2] = rng.permutation(xyz[rows, 2])
    elif mode == "slice_shuffle":
        labels, idx = np.unique(layers, return_inverse=True)
        permuted = np.random.default_rng(seed).permutation(labels)[idx]
        geometry[:, 2] += (permuted - layers) * config["layer_um"]
        layers = permuted
    elif mode == "2d_within_slice":
        geometry = geometry[:, :2]
    elif mode not in {"3d_xyz", "same_layer_only", "3d_adjacent_slices"}:
        raise ValueError(f"Unknown graph mode {mode!r}.")
    if geometry.shape[1] == 3:
        geometry[:, 2] *= z_weight
    if mode in slice_modes:
        src, dst = _slice_neighbors(geometry, layers, config["num_neighbors"],
                                    radius, adjacent=mode != "2d_within_slice")
    else:
        src, dst = _nearest(geometry, config["num_neighbors"], radius)
    if mode == "same_layer_only":
        layers = np.floor(xyz[:, 2] / config["layer_um"])
        keep = layers[src] == layers[dst]
        src, dst = src[keep], dst[keep]
        geometry = geometry[:, :2]

    adjacency = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    degree = np.diff(adjacency.indptr)
    with_self = sparse.eye(n, format="csr", dtype=np.float32) + adjacency
    mean = (sparse.diags((1.0 / (degree + 1)).astype(np.float32)) @ with_self).tocsr()
    src, dst = adjacency.nonzero()
    dz = np.abs(xyz[src, 2] - xyz[dst, 2])
    cross = dz >= config["cross_depth_um"]
    ranges = np.linalg.norm(xyz[src] - xyz[dst], axis=1)
    components, _ = connected_components(adjacency, directed=False)
    stats = {
        "mode": mode, "nodes": n, "directed_edges": len(src), "self_loops_for_gcn": n,
        "mean_degree": float(degree.mean()), "max_degree": int(degree.max()),
        "isolated_spots": int(np.count_nonzero(degree == 0)), "components": int(components),
        "cross_depth_um": config["cross_depth_um"],
        "cross_depth_fraction": float(cross.mean()) if len(cross) else 0.0,
        "cross_slice_fraction": float((np.floor(xyz[src, 2] / config["layer_um"]) !=
                                      np.floor(xyz[dst, 2] / config["layer_um"])).mean()) if len(src) else 0.0,
        "spots_with_cross_depth_fraction": len(np.unique(src[cross])) / n,
        "edge_length_um_quantiles": np.quantile(ranges, [.1, .5, .9]).tolist() if len(ranges) else [],
        "cross_depth_sensitivity": {str(t): float((dz >= t).mean()) if len(dz) else 0.0
                                    for t in (10, 20, 30)},
    }
    return SpatialGraph(adjacency, mean, geometry, stats)


def sample_pairs(graph: SpatialGraph, anchors: np.ndarray, config: dict, rng):
    """Use graph neighbors as positives and sample sufficiently distant negatives."""
    graph_csr = graph.adjacency
    row_start = graph_csr.indptr[anchors]
    degree = graph_csr.indptr[anchors + 1] - row_start
    repeats = config["pair_samples_per_spot"]
    left = np.repeat(anchors[degree > 0], repeats)
    start = np.repeat(row_start[degree > 0], repeats)
    width = np.repeat(degree[degree > 0], repeats)
    pos_right = graph_csr.indices[start + (rng.random(len(start)) * width).astype(np.int64)]
    if not len(left):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    geometry = graph.geometry
    n = len(geometry)
    neg_right = np.full(len(left), -1, dtype=np.int64)
    max_distance = float(np.linalg.norm(np.ptp(geometry, axis=0)))
    for _ in range(16):
        pending = np.flatnonzero(neg_right < 0)
        if not len(pending):
            break
        origin = left[pending]
        candidate = rng.integers(0, n, len(pending))
        distance = np.linalg.norm(geometry[origin] - geometry[candidate], axis=1)
        is_edge = np.asarray(graph_csr[origin, candidate]).ravel() != 0
        accepted = (candidate != origin) & ~is_edge & (distance >= config["negative_distance_um"])
        neg_right[pending[accepted]] = candidate[accepted]

    usable = neg_right >= 0
    src = np.concatenate([left[usable], left[usable]])
    dst = np.concatenate([pos_right[usable], neg_right[usable]])
    match = np.repeat([1.0, 0.0], usable.sum()).astype(np.float32)
    distance = np.linalg.norm(geometry[src] - geometry[dst], axis=1).astype(np.float32)
    distance /= max(max_distance, 1e-12)
    return src, dst, match, distance
