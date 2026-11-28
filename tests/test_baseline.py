from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from starmap_baseline.config import DEFAULT_CONFIG, load_config
from starmap_baseline.data import group_cells, prepare
from starmap_baseline.evaluation import evaluate
from starmap_baseline.graph import build_graph, sample_pairs
from starmap_baseline.model import DeconvolutionEncoder, context, gradient_routing
from starmap_baseline.ot import sinkhorn
from starmap_baseline.runtime import Measurements


@pytest.fixture
def config():
    return load_config(DEFAULT_CONFIG)


def test_prepare_preserves_counts_ids_and_target_isolation(tmp_path, config):
    local = config["data"]
    local.update(root=str(tmp_path), cache=str(tmp_path / "cache"), xyz_scale=[1, 1, 1],
                 block_um=100.0, buffer_um=10.0, cells_per_spot=2, group_radius_um=20.0)
    expression, positions = [], []
    for block in range(9):
        for i in range(12):
            expression.append([i + 1, 3])
            positions.append(f"{block * 100 + 40 + i},10,10,{'B' if i % 2 else 'A'}")
    (tmp_path / "Brain_Deep_STARmap_expression_matrix.csv").write_text(
        "g1,g2\n" + "\n".join(f"{a},{b}" for a, b in expression) + "\n")
    (tmp_path / "Brain_Deep_STARmap_spatial.csv").write_text(
        "x,y,z,FUSEmap_main_level\n" + "\n".join(positions) + "\n")
    cache = prepare(local, Measurements())
    assert prepare(local, Measurements()) == cache
    assert {p.stem for p in (cache / "targets").iterdir()} == {"test", "validation"}
    with np.load(cache / "inputs/reference.npz") as ref:
        used = set(ref["cell_rows"])
    _, results = np.unique(positions, return_counts=True)
    assert np.all(results == 1)
    for split in ("train", "validation", "test"):
        with np.load(cache / "provenance" / f"{split}.npz") as provenance:
            members = provenance["cell_rows"]
            assert len(set(members.ravel())) == members.size
            assert used.isdisjoint(members.ravel())
            used.update(members.ravel())
        with np.load(cache / "inputs" / f"{split}.npz") as inputs:
            np.testing.assert_array_equal(inputs["counts"], np.asarray(expression)[members].sum(axis=1))
            assert set(inputs.files) == {"counts", "xyz", "spot_ids", "genes"}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        with np.load(cache / "inputs" / f"{left}.npz") as a, np.load(cache / "inputs" / f"{right}.npz") as b:
            assert cKDTree(a["xyz"][:, :2]).query(b["xyz"][:, :2])[0].min() >= local["buffer_um"]


def test_group_is_local_even_in_sparse_region():
    coords = np.array([[x, 0, 0] for x in [0, 1, 2, 3, 300, 301, 750]])
    groups = group_cells(coords, np.arange(len(coords)), 2, 3, 500)
    assert groups.shape == (3, 2)
    assert np.max(np.abs(np.diff(coords[groups, 0], axis=1))) <= 3


def test_sparse_graph_xy_and_flatten_equivalent(config):
    xyz = np.array([[i * 100, j * 30, (i + j) * 30] for i in range(4) for j in range(3)])
    graph_config = {**config["graph"], "mode": "2d_xy", "num_neighbors": 2}
    xy = build_graph(xyz, graph_config, 17)
    flat = build_graph(xyz, {**graph_config, "mode": "z_flatten"}, 17)
    assert (xy.adjacency != flat.adjacency).nnz == 0
    assert (xy.adjacency != xy.adjacency.T).nnz == 0
    np.testing.assert_allclose(np.asarray(xy.mean.sum(axis=1)).ravel(), 1)
    training = {**config["training"], "negative_distance_um": 150}
    src, dst, targets, distances = sample_pairs(xy, np.arange(len(xyz)), training, np.random.default_rng(17))
    assert len(src) > 0
    np.testing.assert_array_equal(np.asarray(xy.adjacency[src, dst]).ravel(), targets)
    assert np.all((distances >= 0) & (distances <= 1))


@pytest.mark.parametrize("architecture", ["shared_mlp", "hybrid", "independent"])
def test_exact_halo_and_gradient_paths(config, architecture):
    torch.manual_seed(17)
    device = torch.device("cpu")
    xyz = np.random.default_rng(17).random((20, 3))
    graph = build_graph(xyz, config["graph"], 17)
    model = DeconvolutionEncoder(8, {**config["model"], "architecture": architecture})
    adjacency = graph.mean if model.spatial is not None else None
    x, ref = torch.rand(20, 8), torch.rand(4, 8)
    requested = np.array([0, 6, 14])
    value, targets, adj = context(x, np.arange(len(x)), adjacency, device)
    full = model.encode_spot(value, targets, adj)
    value, targets, adj = context(x, requested, adjacency, device)
    subset = model.encode_spot(value, targets, adj)
    torch.testing.assert_close(subset, full[requested])
    spot_mse = (model.decoder(subset) - x[requested]).square().mean()
    ref_mse = (model.decoder(model.encode_reference(ref)) - ref).square().mean()
    routing = gradient_routing(model, spot_mse, ref_mse)
    assert routing["reference"].get("spot_gcn", 0.0) == 0.0
    assert routing["reference"]["decoder"] > 0
    if architecture == "independent":
        assert routing["reference"]["expression_encoder"] == 0
        assert routing["spot"]["independent_reference"] == 0
    if architecture == "hybrid":
        assert routing["reference"]["expression_encoder"] > 0
        assert routing["spot"]["expression_encoder"] > 0


def test_balanced_and_semirelaxed_marginals(config):
    cost = torch.tensor([[0., 1.], [0., 1.], [0.2, 1.]], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([.25, .25, .5], dtype=torch.float64)
    b = torch.tensor([.6, .4], dtype=torch.float64)
    params = {**config["ot"], "tolerance": 1e-10, "mode": "balanced"}
    prediction, info = sinkhorn(cost, a, b, params)
    assert not prediction.requires_grad
    assert info["converged"]
    torch.testing.assert_close(prediction.sum(1), torch.ones_like(a))
    torch.testing.assert_close((a[:, None] * prediction).sum(0), b)
    soft, info = sinkhorn(cost, a, b, {**params, "mode": "semirelaxed"})
    torch.testing.assert_close(soft.sum(1), torch.ones_like(a))
    assert info["converged"]
    assert (a * soft[:, 0]).sum() > b[0]


def test_evaluation_joins_spot_ids_and_type_names(tmp_path: Path):
    target = tmp_path / "target.npz"
    truth = np.array([[.1, .9], [.8, .2]], dtype=np.float32)
    np.savez(target, proportions=truth, spot_ids=["spot1", "spot2"], types=["A", "B"])
    metrics = evaluate(target, np.array(["spot2", "spot1"]), np.array(["B", "A"]), truth[::-1, ::-1],
                       np.array([[0, 0, 5], [0, 0, 1]]))
    assert metrics["mae"] == 0
    assert metrics["macro_pearson"] == pytest.approx(1.0)
