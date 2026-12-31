"""Searches over the weights of a fixed network, without backpropagation: PSO (Ch. 7), DE (Ch. 9), PSO-DE (Ch. 10).

Each function minimises ``f`` from a starting population and returns the best vector and the best value per
iteration.
"""
import numpy as np

PSO = {"particles": 25, "c1": 1.5, "c2": 1.0, "w": 0.6}  # Table 7.1
DE = {"population": 20, "F": 0.5, "CR": 0.5}  # Section 9.4
HYBRID = {"population": 20, "F": 0.5, "CR": 0.5, "c1": 1.5, "c2": 1.0, "w": 0.6}  # Section 10.4


def pso(f, pop, iterations, rng, c1, c2, w, **_):
    """Global-best PSO."""
    x, v = pop.copy(), np.zeros_like(pop)
    best, cost = x.copy(), np.array([f(i) for i in x])
    g, curve = int(cost.argmin()), [cost.min()]
    for _ in range(iterations):
        r1, r2 = rng.random(x.shape, np.float32), rng.random(x.shape, np.float32)
        v = w * v + c1 * r1 * (best - x) + c2 * r2 * (best[g] - x)
        x = x + v
        new = np.array([f(i) for i in x])
        better = new < cost
        best[better], cost[better] = x[better], new[better]
        g = int(cost.argmin())
        curve.append(cost[g])
    return best[g], np.array(curve)


def _trial(x, i, F, CR, rng):
    """DE/rand/1/bin."""
    a, b, c = rng.choice([j for j in range(len(x)) if j != i], 3, replace=False)
    take = rng.random(x.shape[1], np.float32) < CR
    take[rng.integers(x.shape[1])] = True
    return np.where(take, x[c] + F * (x[a] - x[b]), x[i])


def de(f, pop, iterations, rng, F, CR, **_):
    x, cost = pop.copy(), np.array([f(i) for i in pop])
    curve = [cost.min()]
    for _ in range(iterations):
        old = x.copy()
        for i in range(len(x)):
            u = _trial(old, i, F, CR, rng)
            fu = f(u)
            if fu <= cost[i]:
                x[i], cost[i] = u, fu
        curve.append(cost.min())
    return x[cost.argmin()], np.array(curve)


def pso_de(f, pop, iterations, rng, F, CR, c1, c2, w, **_):
    """DE until the trial vector; if the trial isn't better, a PSO step makes a second candidate (Section 10.3)."""
    x, v, cost = pop.copy(), np.zeros_like(pop), np.array([f(i) for i in pop])
    best, best_cost = x.copy(), cost.copy()
    curve = [cost.min()]
    for _ in range(iterations):
        old, g = x.copy(), int(best_cost.argmin())
        for i in range(len(x)):
            u = _trial(old, i, F, CR, rng)
            fu = f(u)
            if fu < cost[i]:
                x[i], cost[i] = u, fu
            else:
                r1, r2 = rng.random(x.shape[1], np.float32), rng.random(x.shape[1], np.float32)
                v[i] = w * v[i] + c1 * r1 * (best[i] - x[i]) + c2 * r2 * (best[g] - x[i])
                x[i] = x[i] + v[i]
                cost[i] = f(x[i])
            if cost[i] < best_cost[i]:
                best[i], best_cost[i] = x[i], cost[i]
        curve.append(best_cost.min())
    return best[best_cost.argmin()], np.array(curve)
