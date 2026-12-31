"""Run the experiments: python -m ann_opt.run [taguchi] [ann] [ge] [pso] [de] [pso_de] [long] [trees] [report]

With no argument, everything runs in order. Results go to results/. Every method is tested on the same
held-out 20%, with 25 seeds, as in the t-tests of Chapter 11.
"""
import argparse
import os
import time

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from . import data, grammar, metrics, swarm, taguchi
from .network import initial, predict, sizes, train

OUT = data.ROOT / "results"
RUNS, REPEATS = 25, 3
HIDDEN = (256, 128, 64, 64)  # Section 7.3.3, ReLU and He uniform
ITERATIONS, SAMPLE = 100, 5000  # not in the dissertation: iterations, and training records behind the fitness
STEPS = ["taguchi", "ann", "ge", "pso", "de", "pso_de", "long", "trees", "report"]
LABELS = {"ann": "ANN", "pso": "PSO-ANN", "ge": "GE-ANN", "de": "DE-ANN", "pso_de": "PSO-DE-ANN", "tree": "C4.5",
          "forest": "Random Forest"}


def parallel(f, items):
    return Parallel(n_jobs=-1)(delayed(f)(*i) for i in items)


def rows(method, run, p_train, y_train, p_test, y_test, **extra):
    return [{"method": method, "run": run, "set": s, **metrics.scores(y, p), **extra}
            for s, y, p in (("train", y_train, p_train), ("test", y_test, p_test))]


def save(name, parts):
    pd.DataFrame([r for part in parts for r in part]).to_csv(OUT / f"runs_{name}.csv", index=False, float_format="%.6f")


# Taguchi (Ch. 6) ----------------------------------------------------------------------------------

def _trial(t, repeat):
    x, _, y, _ = data.load()
    c, share = taguchi.settings(taguchi.PLAN[t])
    a, b, ya, yb = data.validation_split(x, y, share, seed=repeat)
    return {"trial": t + 1, "repeat": repeat, **metrics.scores(yb, predict(train(a, ya, c, repeat), b, c.hidden, c.activation))}


def run_taguchi():
    d = pd.DataFrame(parallel(_trial, [(t, r) for t in range(48) for r in range(REPEATS)]))
    d.to_csv(OUT / "taguchi_trials.csv", index=False, float_format="%.6f")
    sn = taguchi.signal_to_noise(d.pivot(index="trial", columns="repeat", values="accuracy"))
    e = pd.DataFrame(taguchi.main_effects(sn), index=list(taguchi.LEVELS), columns=[1, 2, 3, 4])
    e["best_level"] = taguchi.best_levels(sn)
    e["best_value"] = [str(v[i - 1]) for v, i in zip(taguchi.LEVELS.values(), e["best_level"])]
    e.to_csv(OUT / "taguchi_effects.csv", index_label="factor", float_format="%.5f")


def baseline():
    return taguchi.settings(pd.read_csv(OUT / "taguchi_effects.csv")["best_level"].to_numpy())[0]


def _backprop(method, c, run):
    x, xt, y, yt = data.load()
    w = train(x, y, c, run)
    return rows(method, run, predict(w, x, c.hidden, c.activation), y, predict(w, xt, c.hidden, c.activation), yt)


def run_ann():
    save("ann", parallel(_backprop, [("ann", baseline(), r) for r in range(RUNS)]))


# grammatical evolution (Ch. 8) --------------------------------------------------------------------

def _grammar_mse(rule, batch):
    x, _, y, _ = data.load()
    a, b, ya, yb = data.validation_split(x, y, 0.8)
    c = grammar.settings(rule, batch)
    mse = float(np.mean((predict(train(a, ya, c, 0), b, c.hidden, c.activation) - yb) ** 2))
    return mse if np.isfinite(mse) else np.inf


def run_ge():
    """The grammar has only 324 sentences, so each is scored once and the 25 searches share the table."""
    batch, rules = baseline().batch, list(np.ndindex(*map(len, grammar.GRAMMAR.values())))
    table = dict(zip(rules, parallel(_grammar_mse, [(r, batch) for r in rules])))
    pd.DataFrame([dict(zip(grammar.GRAMMAR, (v[i] for v, i in zip(grammar.GRAMMAR.values(), r))), mse=m)
                  for r, m in table.items()]).to_csv(OUT / "ge_grammar.csv", index=False, float_format="%.6f")
    best = [grammar.evolve(table.__getitem__, np.random.default_rng(r), **grammar.GE)[0] for r in range(RUNS)]
    save("ge", parallel(_backprop, [("ge", grammar.settings(b, batch), r) for r, b in enumerate(best)]))
    pd.DataFrame([{"run": r, **{k: v[i] for (k, v), i in zip(grammar.GRAMMAR.items(), b)}, "mse": table[b],
                   "rank": 1 + sum(m < table[b] for m in table.values())} for r, b in enumerate(best)]
                 ).to_csv(OUT / "ge_best.csv", index=False, float_format="%.6f")


# searches over the weights (Ch. 7, 9 and 10) ------------------------------------------------------

def _search(method, run, iterations=ITERATIONS):
    x, xt, y, yt = data.load()
    rng, t = np.random.default_rng(run), time.time()
    par = {"pso": swarm.PSO, "de": swarm.DE, "pso_de": swarm.HYBRID}[method]
    n = par.get("particles") or par["population"]
    pop = np.stack([initial(sizes(x.shape[1], HIDDEN), "he", rng) for _ in range(n)])
    pick = rng.choice(len(x), SAMPLE, replace=False)
    xs, ys = x[pick], y[pick]
    w, curve = getattr(swarm, method)(lambda v: metrics.log_loss(ys, predict(v, xs, HIDDEN, "relu")), pop, iterations,
                                      rng, **par)
    return (rows(method, run, predict(w, x, HIDDEN, "relu"), y, predict(w, xt, HIDDEN, "relu"), yt,
                 seconds=time.time() - t), curve)


def run_search(method):
    r = parallel(_search, [(method, k) for k in range(RUNS)])
    save(method, [a for a, _ in r])
    pd.DataFrame(np.array([c for _, c in r]).T).to_csv(OUT / f"curve_{method}.csv", index_label="iteration",
                                                        float_format="%.6f")


def run_long():
    """Is the hybrid held back by the number of iterations? Five times as many, with 6 seeds."""
    save("pso_de_500", [a for a, _ in parallel(_search, [("pso_de", k, 5 * ITERATIONS) for k in range(6)])])


# reference methods (Sections 5.6.3 and 5.6.4) -----------------------------------------------------

def _tree(run):
    x, xt, y, yt = data.load()
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=7, random_state=run).fit(x, y)
    forest = RandomForestClassifier(300, max_depth=110, max_features=3, min_samples_leaf=3, min_samples_split=12,
                                    random_state=run).fit(x, y)
    return [r for name, m in (("tree", tree), ("forest", forest))
            for r in rows(name, run, m.predict_proba(x)[:, 1], y, m.predict_proba(xt)[:, 1], yt)]


def run_trees():
    save("trees", parallel(_tree, [(r,) for r in range(RUNS)]))


# report (Ch. 11) ----------------------------------------------------------------------------------

def run_report():
    d = pd.concat([pd.read_csv(OUT / f"runs_{n}.csv") for n in ("ann", "pso", "ge", "de", "pso_de", "trees")])
    d["method"] = d["method"].map(LABELS)
    for s in ("train", "test"):
        g = d[d.set == s].groupby("method")[metrics.NAMES]
        for name, t in (("mean", g.mean()), ("sd", g.std())):
            t.T[list(LABELS.values())].to_csv(OUT / f"summary_{s}_{name}.csv", index_label="metric", float_format="%.4f")
    acc = d[d.set == "test"].pivot(index="run", columns="method", values="accuracy")
    out = []
    for rival in [m for m in LABELS.values() if m != "PSO-DE-ANN"]:
        t = stats.ttest_ind(acc["PSO-DE-ANN"], acc[rival], equal_var=False)
        out.append({"comparison": f"PSO-DE-ANN vs {rival}", "mean_difference": acc["PSO-DE-ANN"].mean() - acc[rival].mean(),
                    "t": t.statistic, "df": t.df, "p_two_tailed": t.pvalue})
    pd.DataFrame(out).to_csv(OUT / "t_tests.csv", index=False, float_format="%.6g")
    print(pd.read_csv(OUT / "summary_test_mean.csv").to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("steps", nargs="*", metavar="step", help=", ".join(STEPS))
    chosen = p.parse_args().steps or STEPS
    if set(chosen) - set(STEPS):
        p.error(f"steps are {', '.join(STEPS)}")
    OUT.mkdir(exist_ok=True)
    for s in STEPS:
        if s in chosen:
            t = time.time()
            run_search(s) if s in ("pso", "de", "pso_de") else globals()[f"run_{s}"]()
            print(f"{s}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
