"""Unchanged NumPy CPU network/Adam implementation from the legacy archive."""

import numpy as np


class _QNetwork:
    """Two ReLU hidden layers and a linear head, optimized with Adam."""

    def __init__(self, inputs, width, actions, lr, rng):
        def weights(n_in, n_out):
            return (rng.standard_normal((n_in, n_out)) *
                    np.sqrt(2.0 / n_in)).astype(np.float32)

        self.params = [
            weights(inputs, width), np.zeros(width, dtype=np.float32),
            weights(width, width), np.zeros(width, dtype=np.float32),
            np.zeros((width, actions), dtype=np.float32),
            np.zeros(actions, dtype=np.float32),
        ]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.iteration = 0
        self.lr = lr

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.maximum(x @ w1 + b1, 0)
        h2 = np.maximum(h1 @ w2 + b2, 0)
        return h1, h2, h2 @ w3 + b3

    def update(self, x, actions, labels, weights, domain_batch_size):
        # For a joint batch, each domain contributes its own mean loss.
        # In particular, never renormalize the source weights to sum to one.
        h1, h2, q = self.forward(x)
        rows = np.arange(actions.size)
        grad_q = np.zeros_like(q)
        grad_q[rows, actions] = (
            (2.0 / domain_batch_size) * weights * (q[rows, actions] - labels)
        )
        grad_h2 = (grad_q @ self.params[4].T) * (h2 > 0)
        grad_h1 = (grad_h2 @ self.params[2].T) * (h1 > 0)
        gradients = [
            x.T @ grad_h1, grad_h1.sum(axis=0),
            h1.T @ grad_h2, grad_h2.sum(axis=0),
            h2.T @ grad_q, grad_q.sum(axis=0),
        ]
        self.iteration += 1
        first_correction = 1.0 - 0.9 ** self.iteration
        second_correction = 1.0 - 0.999 ** self.iteration
        for p, m, v, g in zip(self.params, self.m, self.v, gradients):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * (g * g)
            p -= self.lr * (m / first_correction) / (
                np.sqrt(v / second_correction) + 1e-8
            )
