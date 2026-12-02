import numpy as np
import torch
from scipy import sparse
from scipy.optimize import minimize

from starmap_baseline.config import DEFAULT_CONFIG, load_config
from starmap_baseline.data import capture_hex_spots, load_inputs
from starmap_baseline.graph import build_graph
from starmap_baseline.proportions import expression_quadratic, fit_proportions, prepare_laplacian


def test_hex_capture_uses_fixed_centers_and_variable_membership():
    xyz = np.array([[0, 0, 1], [20, 0, 3], [30, 0, 3], [0, 0, 11], [100, 0, 2]])
    rows, offsets, centers = capture_hex_spots(xyz, np.arange(5), 55, 100, 10)
    np.testing.assert_array_equal(rows, [0, 1, 4, 3])
    np.testing.assert_array_equal(offsets, [0, 2, 3, 4])
    np.testing.assert_array_equal(centers, [[0, 0, 5], [100, 0, 5], [0, 0, 15]])
    rows, _, _ = capture_hex_spots(xyz, np.arange(5), 55, 100, 10, block_um=200)
    assert len(rows) == 0


def test_slice_graph_preserves_budget_and_excludes_nonadjacent_slices():
    xyz = np.array([[0, 0, 5], [20, 0, 5], [0, 0, 15], [0, 0, 35], [2, 0, 35]])
    config = {**load_config(DEFAULT_CONFIG)["graph"], "layer_um": 10., "num_neighbors": 2}
    for mode, max_depth in (("2d_within_slice", 0), ("3d_adjacent_slices", 10)):
        graph = build_graph(xyz, {**config, "mode": mode}, 17)
        a, b = graph.adjacency.nonzero()
        assert np.max(abs(xyz[a, 2] - xyz[b, 2])) <= max_depth
        assert np.all(a != b)
        assert (graph.adjacency != graph.adjacency.T).nnz == 0
    assert build_graph(xyz, {**config, "mode": "3d_adjacent_slices"}, 17).adjacency[0, 2] == 1


def test_sparse_spot_cache_can_feed_both_readers(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    np.savez(root / "test.npz", xyz=np.array([[0, 0, 0], [1, 0, 0]]),
             genes=["a", "b"], spot_ids=["s1", "s2"])
    expected = sparse.csr_matrix([[1, 0], [0, 2]], dtype=np.float32)
    sparse.save_npz(root / "test_counts.npz", expected)
    np.testing.assert_array_equal(load_inputs(tmp_path, "test")["counts"], expected.toarray())
    value = load_inputs(tmp_path, "test", 1, sparse_counts=True)["counts"]
    assert sparse.issparse(value)
    np.testing.assert_array_equal(value.toarray(), [[1, 0]])


def test_centered_compact_solver_agrees_with_full_expression_objective():
    device = torch.device("cpu")
    reference = np.array([[8, 2, 0], [2, 2, 6], [1, 7, 2]], dtype=np.float32)
    counts = np.array([[5, 3, 2], [2, 5, 3]], dtype=np.float32)
    strength = .04
    gram, correlations = expression_quadratic(sparse.csr_matrix(counts), reference, 1, device)
    adjacency = sparse.csr_matrix([[0, 1], [1, 0]], dtype=np.float32)
    graph = prepare_laplacian(adjacency, device)
    p, info = fit_proportions(gram, correlations, graph, strength, 400, tolerance=1e-6)
    normalized_reference = reference / 10
    normalized_counts = counts / 10
    bound = np.linalg.eigvalsh(normalized_reference @ normalized_reference.T).max()

    def loss(value):
        p = value.reshape(2, 3)
        return ((p @ normalized_reference - normalized_counts)**2).sum() / (2 * bound) + (
            strength * ((p[0] - p[1])**2).sum() / 2)

    result = minimize(loss, np.full(6, 1 / 3), bounds=[(0, 1)] * 6,
                      constraints={"type": "eq", "fun": lambda v: v.reshape(2, 3).sum(1) - 1},
                      method="SLSQP", options={"ftol": 1e-11})
    assert result.success and info["converged"]
    np.testing.assert_allclose(p.numpy(), result.x.reshape(2, 3), atol=1e-4)
    np.testing.assert_allclose(p.sum(dim=1).numpy(), np.ones(2), atol=1e-7)
