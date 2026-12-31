"""Feedforward network with one sigmoid output, trained by backpropagation (Section 6.2).

All weights are in one flat vector, so the same network serves backpropagation (Ch. 6 and 8) and the
searches over the weights (Ch. 7, 9 and 10). Optimiser constants are the defaults of Keras.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numba import njit

ACT = {"relu": 0, "tanh": 1, "sigmoid": 2, "softmax": 3}
OPT = {"sgd": 0, "adam": 1, "adagrad": 2, "adadelta": 3}


@dataclass(frozen=True)
class Settings:
    hidden: Tuple[int, ...]
    activation: str
    init: str
    optimizer: str
    learning_rate: float
    batch: int
    epochs: int
    momentum: float = 0.0


def sizes(n_in, hidden):
    return np.array([n_in, *hidden, 1], np.int64)


def n_weights(s):
    return int(sum(a * b + b for a, b in zip(s, s[1:])))


def initial(s, scheme, rng):
    """Uniform(-0.05, 0.05), Xavier (Glorot), He or LeCun, all uniform; biases start at 0."""
    out = []
    for a, b in zip(s, s[1:]):
        lim = {"uniform": 0.05, "xavier": np.sqrt(6 / (a + b)), "he": np.sqrt(6 / a), "lecun": np.sqrt(3 / a)}[scheme]
        out += [rng.uniform(-lim, lim, a * b), np.zeros(b)]
    return np.concatenate(out).astype(np.float32)


@njit(cache=True, fastmath=True)
def _activate(z, act):
    n, m = z.shape
    for i in range(n):
        if act == 3:
            top = z[i].max()
            total = np.float32(0)
            for j in range(m):
                z[i, j] = np.exp(z[i, j] - top)
                total += z[i, j]
            for j in range(m):
                z[i, j] /= total
        else:
            for j in range(m):
                v = z[i, j]
                if act == 0:
                    z[i, j] = v if v > 0 else np.float32(0)
                elif act == 1:
                    z[i, j] = np.tanh(v)
                else:
                    z[i, j] = np.float32(1) / (np.float32(1) + np.exp(-v))


@njit(cache=True, fastmath=True)
def _back_activation(g, h, act):
    n, m = g.shape
    for i in range(n):
        if act == 3:
            dot = np.float32(0)
            for j in range(m):
                dot += g[i, j] * h[i, j]
            for j in range(m):
                g[i, j] = h[i, j] * (g[i, j] - dot)
        else:
            for j in range(m):
                v = h[i, j]
                if act == 0:
                    g[i, j] = g[i, j] if v > 0 else np.float32(0)
                elif act == 1:
                    g[i, j] *= np.float32(1) - v * v
                else:
                    g[i, j] *= v * (np.float32(1) - v)


@njit(cache=True)
def gradient(w, s, act, x, y, g):
    """Fill g with the gradient of the mean binary cross-entropy and return the output."""
    layers = len(s) - 1
    hs, starts, k, h = [x], np.zeros(layers, np.int64), 0, x
    for q in range(layers):
        a, b = s[q], s[q + 1]
        starts[q] = k
        z = np.dot(h, w[k:k + a * b].reshape(a, b)) + w[k + a * b:k + a * b + b]
        _activate(z, act if q < layers - 1 else 2)
        hs.append(z)
        h, k = z, k + a * b + b
    d = np.empty((len(y), 1), np.float32)
    for i in range(len(y)):
        d[i, 0] = (h[i, 0] - y[i]) / len(y)
    for q in range(layers - 1, -1, -1):
        a, b, k = s[q], s[q + 1], starts[q]
        g[k:k + a * b] = np.dot(hs[q].T, d).ravel()
        for j in range(b):
            g[k + a * b + j] = d[:, j].sum()
        if q:
            d = np.dot(d, w[k:k + a * b].reshape(a, b).T)
            _back_activation(d, hs[q], act)
    return h[:, 0]


@njit(cache=True)
def _train(w, s, act, x, y, batch, epochs, opt, lr, momentum, seed):
    np.random.seed(seed)
    n, g = len(x), np.empty_like(w)
    m = np.zeros_like(w)
    v = np.full_like(w, 0.1) if opt == 2 else np.zeros_like(w)
    t, b1, b2 = 0, 0.9, 0.999
    for _ in range(epochs):
        order = np.random.permutation(n)
        for at in range(0, n, batch):
            idx = order[at:at + batch]
            gradient(w, s, act, x[idx], y[idx], g)
            t += 1
            if opt == 0:
                for i in range(len(w)):
                    m[i] = momentum * m[i] - lr * g[i]
                    w[i] += m[i]
            elif opt == 1:
                step = lr * np.sqrt(1 - b2 ** t) / (1 - b1 ** t)
                for i in range(len(w)):
                    m[i] = b1 * m[i] + (1 - b1) * g[i]
                    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]
                    w[i] -= step * m[i] / (np.sqrt(v[i]) + 1e-7)
            elif opt == 2:
                for i in range(len(w)):
                    v[i] += g[i] * g[i]
                    w[i] -= lr * g[i] / np.sqrt(v[i] + 1e-7)
            else:
                for i in range(len(w)):
                    v[i] = 0.95 * v[i] + 0.05 * g[i] * g[i]
                    step = np.sqrt(m[i] + 1e-7) / np.sqrt(v[i] + 1e-7) * g[i]
                    m[i] = 0.95 * m[i] + 0.05 * step * step
                    w[i] -= lr * step
    return w


def train(x, y, c: Settings, seed):
    s = sizes(x.shape[1], c.hidden)
    w = initial(s, c.init, np.random.default_rng(seed))
    return _train(w, s, ACT[c.activation], x, y, c.batch, c.epochs, OPT[c.optimizer], c.learning_rate, c.momentum, seed)


def predict(w, x, hidden, activation):
    """Probability of default."""
    s, h, k = sizes(x.shape[1], hidden), x, 0
    for q, (a, b) in enumerate(zip(s, s[1:])):
        h = h @ w[k:k + a * b].reshape(a, b) + w[k + a * b:k + a * b + b]
        _activate(h, ACT[activation] if q < len(s) - 2 else 2)
        k += a * b + b
    return h[:, 0]
