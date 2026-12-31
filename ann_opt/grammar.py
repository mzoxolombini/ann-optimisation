"""Grammatical evolution of the settings of the network (Ch. 8), with the grammar of Section 3.3.2."""
import numpy as np

from .network import Settings

GRAMMAR = {
    "hnodes": [6, 24],
    "node_type": ["sigmoid", "tanh", "softmax"],
    "epochs": [25, 50, 100],
    "learn_rate": [0.01, 0.1, 0.2],
    "n_h_layers": [1, 3, 4],
    "w_initializer": ["xavier", "he"],
}
GE = {"population": 50, "tournament": 5, "crossover": 0.20, "mutation": 0.025, "generations": 10}


def decode(codons):
    """Rule = codon mod number of productions, one 8-bit codon per non-terminal."""
    return tuple(int(c) % len(v) for c, v in zip(codons, GRAMMAR.values()))


def settings(rule, batch):
    p = {k: v[i] for (k, v), i in zip(GRAMMAR.items(), rule)}
    return Settings((p["hnodes"],) * p["n_h_layers"], p["node_type"], p["w_initializer"], "sgd",
                    p["learn_rate"], batch, p["epochs"])


def evolve(f, rng, population, tournament, crossover, mutation, generations):
    """Minimise f(rule). Generational, with one elite."""
    n = len(GRAMMAR)
    pop = rng.integers(0, 256, (population, n))
    cost = np.array([f(decode(p)) for p in pop])
    curve = [cost.min()]

    def parent():
        k = rng.integers(0, population, tournament)
        return pop[k[cost[k].argmin()]].copy()

    for _ in range(generations):
        children = [pop[cost.argmin()].copy()]
        while len(children) < population:
            a, b = parent(), parent()
            if rng.random() < crossover:
                k = rng.integers(1, n)
                a[k:], b[k:] = b[k:].copy(), a[k:].copy()
            for c in (a, b):
                hit = rng.random(n) <= mutation
                c[hit] = rng.integers(0, 256, hit.sum())
                children.append(c)
        pop = np.array(children[:population])
        cost = np.array([f(decode(p)) for p in pop])
        curve.append(cost.min())
    return decode(pop[cost.argmin()]), np.array(curve)
