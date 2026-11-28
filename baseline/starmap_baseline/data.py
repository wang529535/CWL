"""Read published cell tables and prepare immutable, split-local pseudo-spots."""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import shutil
import tempfile
from itertools import islice
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .runtime import Measurements, read_json, sha256_file, write_json

PREFIXES = {"main": "Brain_Deep_STARmap_", "replicate": "Brain_Deep_STARmap_replicate_"}
SPLITS = ("train", "validation", "test")
CACHE_VERSION = 1


def files_for(root: Path, sample: str) -> tuple[Path, Path]:
    prefix = PREFIXES[sample]
    return root / f"{prefix}expression_matrix.csv", root / f"{prefix}spatial.csv"


def read_tables(paths: tuple[Path, Path], chunk_rows: int):
    with paths[1].open(newline="") as stream:
        rows = csv.DictReader(stream)
        spatial = [(float(r["x"]), float(r["y"]), float(r["z"]), r["FUSEmap_main_level"])
                   for r in rows]
    xyz = np.array([row[:3] for row in spatial], dtype=np.float64)
    labels = np.array([row[3].strip() for row in spatial])
    if not len(xyz) or not np.isfinite(xyz).all() or np.any(labels == ""):
        raise ValueError("Coordinates and type labels must be present and finite.")

    blocks = []
    with paths[0].open("rb") as stream:
        genes = np.array(next(csv.reader([next(stream).decode("utf-8-sig")])))
        if len(set(genes)) != len(genes) or np.any(genes == ""):
            raise ValueError("Gene names must be unique and nonempty.")
        while lines := list(islice(stream, chunk_rows)):
            if any(line.translate(None, b"0123456789,\r\n") for line in lines):
                raise ValueError("Expected raw integer count text, without log or normalized values.")
            chunk = np.loadtxt(lines, delimiter=",", dtype=np.int32, ndmin=2)
            if chunk.shape[1] != len(genes) or np.any(chunk < 0):
                raise ValueError("Expected nonnegative integer counts in published gene order.")
            blocks.append(sparse.csr_matrix(chunk))
    counts = sparse.vstack(blocks, format="csr")
    if counts.shape[0] != len(xyz):
        raise ValueError(f"Expression and coordinate row counts disagree: {counts.shape[0]} and {len(xyz)}.")
    return counts, genes, xyz, labels


def spatial_splits(xyz: np.ndarray, ids: np.ndarray, config: dict):
    """Assign XY blocks across the full depth, then remove a physical boundary buffer."""
    fractions = np.asarray(config["split_fractions"], dtype=np.float64)
    if fractions.shape != (3,) or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError("Provide three positive spatial split fractions that sum to one.")
    keys, inverse, sizes = np.unique(
        np.floor(xyz[ids, :2] / config["block_um"]).astype(np.int64),
        axis=0, return_inverse=True, return_counts=True,
    )
    if len(keys) < 3:
        raise ValueError("At least three XY blocks are needed for spatial splitting.")
    rng = np.random.default_rng(config["split_seed"])
    assignment = np.empty(len(keys), dtype=np.int64)
    totals = np.zeros(3)
    # Spatial blocks are indivisible and assigned toward the target cell counts.
    order = rng.permutation(len(keys))
    for pos in order:
        split = np.argmax(fractions * len(ids) - totals)
        assignment[pos] = split
        totals[split] += sizes[pos]
    by_split = [ids[assignment[inverse] == split] for split in range(3)]
    buffered = {}
    for index, name in enumerate(SPLITS):
        cells = by_split[index]
        elsewhere = np.concatenate([other for j, other in enumerate(by_split) if j != index])
        if not len(cells):
            raise ValueError(f"The physical split {name} has no cells.")
        if config["buffer_um"] > 0:
            distance, _ = cKDTree(xyz[elsewhere, :2]).query(xyz[cells, :2], k=1)
            cells = cells[distance >= config["buffer_um"]]
        if not len(cells):
            raise ValueError(f"The boundary buffer removed every cell in {name}.")
        buffered[name] = cells
    return buffered, {name: keys[assignment == i].tolist() for i, name in enumerate(SPLITS)}


def take_reference(cells: np.ndarray, label_index: np.ndarray, n_types: int, config: dict):
    rng = np.random.default_rng(config["split_seed"] + 1)
    ref = []
    for i in range(n_types):
        eligible = cells[label_index[cells] == i]
        if len(eligible) < 2:
            raise ValueError(f"Type index {i} has fewer than two eligible training cells.")
        count = min(len(eligible) - 1, max(1, round(len(eligible) * config["reference_fraction"])))
        ref.extend(rng.choice(eligible, count, replace=False).tolist())
    ref = np.sort(ref)
    return ref, cells[~np.isin(cells, ref)]


def group_cells(xyz: np.ndarray, cells: np.ndarray, group_size: int, radius: float, block_um: float):
    """Greedily assign disjoint fixed-size groups within XY blocks and a 3D radius."""
    if group_size < 2 or radius <= 0:
        raise ValueError("Pseudo-spots require at least two cells and a positive grouping radius.")
    keys = np.floor(xyz[cells, :2] / block_um).astype(np.int64)
    _, region = np.unique(keys, axis=0, return_inverse=True)
    groups = []
    for block in np.unique(region):
        ids = np.sort(cells[region == block])
        if len(ids) < group_size:
            continue
        points = xyz[ids]
        tree = cKDTree(points)
        available = np.ones(len(ids), dtype=bool)
        initial = min(len(ids), max(group_size * 3, 32))
        _, neighbors = tree.query(points, k=initial, distance_upper_bound=radius)
        order = np.lexsort((ids, points[:, 2], points[:, 1], points[:, 0]))
        for anchor in order:
            if not available[anchor]:
                continue
            near = neighbors[anchor]
            near = near[near < len(ids)]
            near = near[available[near]]
            if len(near) < group_size and len(near) < initial and initial < len(ids):
                local = np.asarray(tree.query_ball_point(points[anchor], radius), dtype=np.int64)
                local = local[available[local]]
                dist2 = ((points[local] - points[anchor]) ** 2).sum(axis=1)
                near = local[np.lexsort((ids[local], dist2))]
            if len(near) >= group_size:
                selected = near[:group_size]
                groups.append(ids[selected])
                available[selected] = False
    return np.array(groups, dtype=np.int64).reshape(-1, group_size)


def aggregate(counts: sparse.csr_matrix, groups: np.ndarray) -> np.ndarray:
    n, k = groups.shape
    matrix = sparse.csr_matrix((np.ones(n * k, dtype=np.int32), groups.ravel(),
                                np.arange(n + 1) * k), shape=(n, counts.shape[0]))
    return (matrix @ counts).toarray().astype(np.float32)


def normalize(counts: np.ndarray, count_scale: float) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Cannot normalize a zero-count profile.")
    return counts / totals * count_scale


def _cache_key(paths, config, reference_cache):
    source = [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    basis = [CACHE_VERSION, config, source, str(reference_cache.resolve()) if reference_cache else None]
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()[:20]


def prepare(config: dict, measurements: Measurements, reference_cache: Path | None = None) -> Path:
    sample = config["sample"]
    if sample == "replicate" and reference_cache is None:
        raise ValueError("An independent replicate requires a frozen main reference cache.")
    if sample == "main" and reference_cache is not None:
        raise ValueError("An external reference cache is only used for the independent replicate.")
    paths = files_for(Path(config["root"]), sample)
    cache = Path(config["cache"]) / f"{sample}-{_cache_key(paths, config, reference_cache)}"
    if (cache / "manifest.json").exists():
        with measurements.phase("cache_lookup"):
            read_json(cache / "manifest.json")
        return cache

    with measurements.phase("read_csv_qc"):
        counts, genes, raw_xyz, labels = read_tables(paths, config["csv_chunk_rows"])
        xyz = raw_xyz * np.asarray(config["xyz_scale"])
        totals = np.asarray(counts.sum(axis=1)).ravel()
        ids = np.flatnonzero(totals > 0)
        types = np.unique(labels)
        type_index = np.searchsorted(types, labels)
        source_hashes = {path.name: sha256_file(path) for path in paths}
        manifest = {
            "sample": sample, "files_sha256": source_hashes, "shape": list(counts.shape),
            "nonzero_fraction": counts.nnz / (counts.shape[0] * counts.shape[1]),
            "zero_count_cells": int((totals == 0).sum()),
            "raw_xyz_min": raw_xyz.min(axis=0).tolist(), "raw_xyz_max": raw_xyz.max(axis=0).tolist(),
            "total_counts_per_cell_quantiles": np.quantile(totals, [0, .5, .95, 1]).tolist(),
            "types": types.tolist(), "type_counts": np.bincount(type_index).tolist(),
            "config": config, "cells_considered": len(ids), "cache_version": CACHE_VERSION,
        }
        if config["max_cells"] and config["max_cells"] < len(ids):
            keep_rng = np.random.default_rng(config["split_seed"] + 2)
            ids = np.sort(keep_rng.choice(ids, config["max_cells"], replace=False))
            manifest["cells_considered"] = len(ids)

    with measurements.phase("spatial_split_reference"):
        if reference_cache is None:
            splits, manifest["xy_blocks"] = spatial_splits(xyz, ids, config)
            manifest["buffer_excluded_cells"] = len(ids) - sum(map(len, splits.values()))
            ref_ids, splits["train"] = take_reference(splits["train"], type_index, len(types), config)
            ref_labels = type_index[ref_ids]
            ref_sizes = np.bincount(ref_labels, minlength=len(types))
            ref_group = sparse.csr_matrix((1.0 / ref_sizes[ref_labels], (ref_labels, ref_ids)),
                                          shape=(len(types), len(raw_xyz)))
            ref_input = {"counts": (ref_group @ counts).toarray().astype(np.float32),
                         "types": types, "genes": genes, "cell_rows": ref_ids, "sizes": ref_sizes}
            manifest["reference_counts"] = ref_sizes.tolist()
            manifest["reference_sample"] = sample
        else:
            with np.load(reference_cache / "inputs" / "reference.npz") as stored:
                ref_input = dict(stored)
            if not np.array_equal(genes, ref_input["genes"]) or not np.array_equal(types, ref_input["types"]):
                raise ValueError("Replicate gene order or type dictionary differs from the frozen reference.")
            splits = {"test": ids}
            manifest["reference_sample"] = "main"
            manifest["frozen_reference_cache"] = str(reference_cache)

    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".prepare-", dir=cache.parent))
    try:
        (temporary / "inputs").mkdir()
        (temporary / "targets").mkdir()
        (temporary / "provenance").mkdir()
        with measurements.phase("pseudospot_aggregate"):
            np.savez(temporary / "inputs" / "reference.npz", **ref_input)
            manifest["splits"] = {}
            for name, cells in splits.items():
                members = group_cells(xyz, cells, config["cells_per_spot"],
                                      config["group_radius_um"], config["block_um"])
                if not len(members):
                    raise ValueError(f"No pseudo-spots generated for {name}.")
                values = aggregate(counts, members)
                expected = np.asarray(counts[members.ravel()].sum(axis=0)).ravel()
                if not np.array_equal(values.sum(axis=0, dtype=np.float64), expected):
                    raise ValueError(f"Raw count conservation failed for {name}.")
                spot_ids = np.array([f"{sample}:{name}:{row}" for row in members.min(axis=1)])
                centers = xyz[members].mean(axis=1)
                np.savez(temporary / "inputs" / f"{name}.npz", counts=values,
                         xyz=centers, spot_ids=spot_ids, genes=genes)
                np.savez(temporary / "provenance" / f"{name}.npz", cell_rows=members,
                         spot_ids=spot_ids, assigned_cell_rows=cells)
                if name != "train":
                    proportions = np.eye(len(types), dtype=np.float32)[type_index[members]].mean(axis=1)
                    np.savez(temporary / "targets" / f"{name}.npz",
                             proportions=proportions, spot_ids=spot_ids, types=types)
                manifest["splits"][name] = {
                    "assigned_cells": len(cells), "grouped_cells": members.size,
                    "ungrouped_cells": len(cells) - members.size, "spots": len(members),
                    "spot_totals_quantiles": np.quantile(values.sum(axis=1), [0, .5, .95, 1]).tolist(),
                }
        manifest["phases"] = measurements.phases
        write_json(temporary / "manifest.json", manifest)
        try:
            temporary.rename(cache)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not (cache / "manifest.json").exists():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return cache


def load_inputs(cache: Path, split: str, max_spots: int = 0) -> dict:
    with np.load(cache / "inputs" / f"{split}.npz") as stored:
        size = len(stored["spot_ids"])
        if 0 < max_spots < size:
            xyz = stored["xyz"]
            xy = xyz[:, :2]
            center = np.median(xy, axis=0)
            closest = np.argsort(((xy - center) ** 2).sum(axis=1), kind="stable")[:max_spots]
            rows = np.sort(closest)
        else:
            rows = slice(None)
        return {k: stored[k] if k == "genes" else stored[k][rows] for k in stored.files}
