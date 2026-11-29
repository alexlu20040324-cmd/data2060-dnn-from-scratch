"""Member A's tests (init/inference) + Member B's tests (loss/backprop/gradcheck/integration).

Run with `python -m pytest tests/test_neural_network.py -q`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gradient_check import check_gradients
from neural_network import NeuralNetwork
from train import train


def make_batch(n=10, d=5, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = np.eye(k)[rng.integers(0, k, n)]
    return X, Y


# Initialization (3)
def test_parameter_shapes_and_count():
    m = NeuralNetwork([16, 64, 32, 7])
    assert [w.shape for w in m.weights] == [(16, 64), (64, 32), (32, 7)]
    assert [b.shape for b in m.biases] == [(64,), (32,), (7,)]
    assert sum(a.size for a in m.weights + m.biases) == 3399


def test_seed_reproducibility():
    a, b = NeuralNetwork([3, 5, 2], 7), NeuralNetwork([3, 5, 2], 7)
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights))


def test_invalid_architecture():
    for layers in ([], [4], [4, 0, 2], [4, -1, 2], [4, 2.5, 2]):
        with pytest.raises(ValueError):
            NeuralNetwork(layers)


# ReLU (2)
def test_relu_values():
    assert np.array_equal(NeuralNetwork.relu([-2., 0., 3.]), [0., 0., 3.])


def test_relu_preserves_shape():
    assert NeuralNetwork.relu(np.ones((2, 3))).shape == (2, 3)


# Sigmoid (2)
def test_sigmoid_at_zero():
    assert NeuralNetwork.sigmoid(np.array([0.]))[0] == pytest.approx(0.5)


def test_sigmoid_large_inputs():
    p = NeuralNetwork.sigmoid(np.array([-1000., 1000.]))
    assert np.all(np.isfinite(p)) and p[0] == pytest.approx(0.) and p[1] == pytest.approx(1.)


# Softmax (3)
def test_softmax_row_sums():
    p = NeuralNetwork.softmax(np.array([[1., 2., 3.], [3., 1., -2.]]))
    assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1.)


def test_softmax_large_logits():
    p = NeuralNetwork.softmax(np.array([[1000., 1001., 1002.], [-1000., -999., -998.]]))
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(axis=1), 1.)


def test_softmax_invariant_to_row_shift():
    z = np.array([[1., 2., 3.]])
    assert np.allclose(NeuralNetwork.softmax(z), NeuralNetwork.softmax(z + 100000.))


# Forward (4)
def test_forward_shape_and_probability():
    p = NeuralNetwork([16, 64, 32, 7]).forward(np.ones((5, 16)))
    assert p.shape == (5, 7) and np.allclose(p.sum(axis=1), 1.)


def test_forward_caches():
    m = NeuralNetwork([4, 5, 3, 2]); m.forward(np.ones((7, 4)))
    assert [a.shape for a in m.activations] == [(7, 4), (7, 5), (7, 3), (7, 2)]
    assert [z.shape for z in m.pre_activations] == [(7, 5), (7, 3), (7, 2)]


def test_forward_known_example():
    m = NeuralNetwork([2, 2, 2])
    m.weights = [np.eye(2), np.eye(2)]
    m.biases = [np.array([0., 0.]), np.array([0., 0.])]
    p = m.forward([[1., -2.]])
    expected = np.exp([1., 0.]) / np.exp([1., 0.]).sum()
    assert np.allclose(p[0], expected)


def test_forward_multiple_depths_and_bad_shape():
    for layers in ([3, 2], [3, 4, 2], [3, 5, 4, 2]):
        assert NeuralNetwork(layers).forward(np.ones((6, 3))).shape == (6, 2)
    with pytest.raises(ValueError):
        NeuralNetwork([3, 2]).forward(np.ones((6, 4)))


# Predict probabilities (2)
def test_predict_proba_shape():
    assert NeuralNetwork([3, 2]).predict_proba(np.ones((5, 3))).shape == (5, 2)


def test_predict_proba_matches_forward():
    m = NeuralNetwork([3, 5, 2]); X = np.array([[1., 2., 3.]])
    assert np.allclose(m.predict_proba(X), m.forward(X))


# Predict (2)
def test_predict_class_indices():
    m = NeuralNetwork([3, 7]); classes = m.predict(np.ones((5, 3)))
    assert classes.shape == (5,) and np.issubdtype(classes.dtype, np.integer)
    assert np.all((0 <= classes) & (classes < 7))


def test_predict_matches_argmax():
    m = NeuralNetwork([2, 2]); X = np.array([[1., 2.], [4., -3.]])
    assert np.array_equal(m.predict(X), m.predict_proba(X).argmax(axis=1))


# ---------------------------------------------------------------- Member B
# Loss (5)
def test_loss_uniform_prediction_is_log_k():
    m = NeuralNetwork([4, 3])
    P = np.full((6, 3), 1 / 3)
    Y = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    assert m.loss(P, Y) == pytest.approx(np.log(3), abs=1e-12)


def test_loss_matches_manual_value():
    m = NeuralNetwork([4, 2])
    P = np.array([[0.7, 0.3], [0.2, 0.8]])
    Y = np.array([[1., 0.], [0., 1.]])
    assert m.loss(P, Y) == pytest.approx(-(np.log(0.7) + np.log(0.8)) / 2, abs=1e-12)


def test_loss_near_perfect_prediction_is_near_zero():
    m = NeuralNetwork([4, 3])
    Y = np.eye(3)[[0, 1, 2]]
    assert m.loss(Y * (1 - 3e-9) + 1e-9, Y) < 1e-7


def test_loss_zero_probability_is_finite():
    m = NeuralNetwork([4, 2])
    assert np.isfinite(m.loss(np.array([[0., 1.]]), np.array([[1., 0.]])))


def test_loss_shape_errors():
    m = NeuralNetwork([4, 3])
    with pytest.raises(ValueError):
        m.loss(np.ones((2, 3)) / 3, np.ones((3, 3)))
    with pytest.raises(ValueError):
        m.loss(np.ones(3) / 3, np.ones(3))


# Backward (6)
def test_backward_requires_forward_first():
    with pytest.raises(RuntimeError):
        NeuralNetwork([5, 4, 3]).backward(np.zeros((2, 3)))


def test_backward_wrong_label_shape_raises():
    m = NeuralNetwork([5, 4, 3]); X, _ = make_batch()
    m.forward(X)
    with pytest.raises(ValueError):
        m.backward(np.zeros((10, 2)))


def test_backward_gradient_shapes_match_parameters():
    m = NeuralNetwork([5, 8, 6, 3]); X, Y = make_batch()
    m.forward(X)
    dW, db = m.backward(Y)
    assert [g.shape for g in dW] == [w.shape for w in m.weights]
    assert [g.shape for g in db] == [b.shape for b in m.biases]


def test_backward_single_layer_closed_form():
    m = NeuralNetwork([5, 3]); X, Y = make_batch()
    P = m.forward(X)
    dW, db = m.backward(Y)
    assert np.allclose(dW[0], X.T @ (P - Y) / len(X), atol=1e-12)
    assert np.allclose(db[0], (P - Y).mean(axis=0), atol=1e-12)


def test_backward_output_bias_gradient_sums_to_zero():
    # rows of (P - Y) each sum to 0 (softmax and one-hot rows both sum to 1)
    m = NeuralNetwork([5, 8, 3]); X, Y = make_batch()
    m.forward(X)
    _, db = m.backward(Y)
    assert db[-1].sum() == pytest.approx(0., abs=1e-12)


def test_backward_does_not_modify_parameters():
    m = NeuralNetwork([5, 8, 3]); X, Y = make_batch()
    before = [w.copy() for w in m.weights] + [b.copy() for b in m.biases]
    m.forward(X); m.backward(Y)
    after = m.weights + m.biases
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


# Gradient checking (6)
@pytest.mark.parametrize("sizes,seed", [
    ([5, 3], 1),             # softmax regression, no hidden layer
    ([5, 8, 3], 2),          # one hidden layer
    ([6, 10, 8, 4], 3),      # two hidden layers
    ([4, 7, 6, 5, 3], 4),    # three hidden layers
])
def test_gradient_check_architectures(sizes, seed):
    m = NeuralNetwork(sizes, random_state=seed)
    rng = np.random.default_rng(seed)
    for b in m.biases:                       # nonzero biases exercise bias gradients
        b[:] = rng.normal(0, 0.1, b.shape)
    X, Y = make_batch(n=12, d=sizes[0], k=sizes[-1], seed=seed)
    r = check_gradients(m, X, Y)
    assert r["passed"], f"max relative error {r['max_error']:.2e}"


def test_gradient_check_batch_of_one():
    m = NeuralNetwork([5, 6, 3], random_state=5); X, Y = make_batch(n=1)
    assert check_gradients(m, X, Y)["passed"]


def test_gradient_check_detects_wrong_gradient():
    # sanity-check the checker itself: a deliberately broken backward must fail
    class Broken(NeuralNetwork):
        def backward(self, Y):
            dW, db = super().backward(Y)
            dW[0] = dW[0] * 1.5
            return dW, db

    m = Broken([5, 6, 3], random_state=6); X, Y = make_batch()
    assert not check_gradients(m, X, Y)["passed"]


# Trainer integration (4)
def test_single_sgd_step_reduces_loss():
    m = NeuralNetwork([5, 8, 3], random_state=7); X, Y = make_batch(n=20)
    before = m.loss(m.forward(X), Y)
    dW, db = m.backward(Y)
    for p, g in zip(m.weights + m.biases, dW + db):
        p -= 0.01 * g
    assert m.loss(m.forward(X), Y) < before


def test_train_learns_separable_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[3, 0], [-3, 0], [0, 3]], dtype=float)
    y = rng.integers(0, 3, 300)
    X = centers[y] + rng.normal(scale=0.5, size=(300, 2))
    m = NeuralNetwork([2, 16, 3], random_state=0)
    h = train(m, X, np.eye(3)[y], epochs=30, batch_size=32, lr=0.1, seed=0)
    assert h["train_loss"][-1] < h["train_loss"][0]
    assert h["train_acc"][-1] > 0.95


def test_train_records_validation_history():
    m = NeuralNetwork([5, 8, 3], random_state=0); X, Y = make_batch(n=40)
    h = train(m, X, Y, epochs=3, batch_size=8, lr=0.05, X_val=X, Y_val=Y)
    assert len(h["val_loss"]) == len(h["val_acc"]) == 3


def test_matches_sklearn_exact_mode():
    pytest.importorskip("sklearn")
    from sklearn_baseline import compare_with_sklearn, glorot_uniform_init
    sizes = [5, 8, 3]
    X, Y = make_batch(n=64, d=5, k=3, seed=9)
    m = NeuralNetwork(sizes, random_state=0)
    m.weights, m.biases = glorot_uniform_init(sizes, seed=0)
    rep = compare_with_sklearn(m, X, Y, X, Y.argmax(1), hidden_layer_sizes=(8,),
                               lr=0.05, batch_size=16, epochs=5, seed=0, shuffle=False)
    assert rep["max_param_diff"] < 1e-8
    assert rep["max_loss_curve_diff"] < 1e-8