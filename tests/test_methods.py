import numpy as np
import pytest
from sklearn import metrics as sk

from ann_opt import grammar, metrics, network, swarm, taguchi


def test_plan_is_orthogonal():
    p = taguchi.PLAN
    assert p.shape == (48, 11)
    for a in range(11):
        assert np.all(np.bincount(p[:, a])[1:] == 12)
        for b in range(a):
            assert np.all(np.bincount((p[:, a] - 1) * 4 + p[:, b] - 1, minlength=16) == 3), (b, a)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.random(500)
    s, h = metrics.scores(y, p), p > 0.5
    assert np.isclose(s["accuracy"], sk.accuracy_score(y, h)) and np.isclose(s["f1"], sk.f1_score(y, h))
    assert np.isclose(s["kappa"], sk.cohen_kappa_score(y, h)) and np.isclose(s["loss"], sk.log_loss(y, p))
    assert np.isclose(s["precision"], sk.precision_score(y, h)) and np.isclose(s["sensitivity"], sk.recall_score(y, h))
    assert np.isclose(s["specificity"], sk.recall_score(y, h, pos_label=0))


@pytest.mark.parametrize("activation", ["tanh", "sigmoid", "softmax", "relu"])
def test_gradient(activation):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(30, 4)).astype(np.float32), rng.integers(0, 2, 30).astype(np.float32)
    s = network.sizes(4, (5, 3))
    w, g = network.initial(s, "he", rng), np.empty(network.n_weights(s), np.float32)
    network.gradient(w, s, network.ACT[activation], x, y, g)
    for i in range(0, len(w), 5):
        up, dn = w.copy(), w.copy()
        up[i] += 1e-3
        dn[i] -= 1e-3
        num = (metrics.log_loss(y, network.predict(up, x, (5, 3), activation))
               - metrics.log_loss(y, network.predict(dn, x, (5, 3), activation))) / 2e-3
        assert abs(num - g[i]) < 2e-3


@pytest.mark.parametrize("optimizer,rate", [("sgd", 0.1), ("adam", 0.01), ("adagrad", 0.1), ("adadelta", 1.0)])
def test_training_learns(optimizer, rate):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(600, 5)).astype(np.float32)
    y = (x[:, 0] * x[:, 1] > 0).astype(np.float32)
    c = network.Settings((12, 12), "tanh", "xavier", optimizer, rate, 10, 60)
    assert metrics.scores(y, network.predict(network.train(x, y, c, 0), x, c.hidden, "tanh"))["accuracy"] > 0.9


@pytest.mark.parametrize("name", ["pso", "de", "pso_de"])
def test_searches_minimise_the_sphere(name):
    rng = np.random.default_rng(3)
    par = {"pso": swarm.PSO, "de": swarm.DE, "pso_de": swarm.HYBRID}[name]
    pop = rng.uniform(-3, 3, (25, 6)).astype(np.float32)
    best, curve = getattr(swarm, name)(lambda v: float((v ** 2).sum()), pop, 150, rng, **par)
    assert curve[-1] < 1e-2 and np.all(np.diff(curve) <= 0) and np.isclose((best ** 2).sum(), curve[-1])


def test_grammar():
    assert grammar.decode([8, 8, 4, 3, 7, 1]) == (0, 2, 1, 0, 1, 1)
    target = (1, 2, 0, 1, 2, 0)
    f = lambda r: sum(a != b for a, b in zip(r, target))
    assert grammar.evolve(f, np.random.default_rng(0), **grammar.GE)[0] == target
