"""Finite-difference gradient checking for NeuralNetwork."""
from __future__ import annotations

import numpy as np


def numerical_gradients(model, X, Y, eps: float = 1e-5):
    """Calculates the central differences
      (L(p+eps) - L(p-eps)) / (2*eps)."""
    def loss_now():
        return model.loss(model.forward(X), Y)

    def grads_for(params):
        out = []
        for p in params:
            g = np.zeros_like(p)
            it = np.nditer(p, flags=["multi_index"])
            for _ in it:
                i = it.multi_index
                old = p[i]
                p[i] = old + eps
                plus = loss_now()
                p[i] = old - eps
                minus = loss_now()
                p[i] = old
                g[i] = (plus - minus) / (2 * eps)
            out.append(g)
        return out

    return grads_for(model.weights), grads_for(model.biases)


def relative_error(a, b, floor: float = 1e-8) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), floor)))


def check_gradients(model, X, Y, eps: float = 1e-5, tol: float = 1e-6) -> dict:
    """Compares backward() to finite differences. Returns a dict that reports results."""
    # numerical pass overwrites the forward() cache
    model.forward(X)
    dW, db = model.backward(Y)
    dW = [g.copy() for g in dW]
    db = [g.copy() for g in db]

    nW, nb = numerical_gradients(model, X, Y, eps)

    w_err = [relative_error(a, n) for a, n in zip(dW, nW)]
    b_err = [relative_error(a, n) for a, n in zip(db, nb)]
    worst = max(w_err + b_err)
    return {"weight_errors": w_err, "bias_errors": b_err, "max_error": worst, "passed": worst < tol}


if __name__ == "__main__":
    from neural_network import NeuralNetwork

    rng = np.random.default_rng(0)
    net = NeuralNetwork([6, 10, 8, 4], random_state=1)
    for b in net.biases: # nonzero biases exercise the bias gradients
        b[:] = rng.normal(0, 0.1, b.shape)
    X = rng.normal(size=(12, 6))
    Y = np.eye(4)[rng.integers(0, 4, 12)]
    r = check_gradients(net, X, Y)
    print(r)
    print("PASS" if r["passed"] else "FAIL")