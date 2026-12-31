"""Taguchi design of the baseline ANN: L48(4^11), Tables 6.1 and 6.2."""
import numpy as np

from .network import Settings

LEVELS = {
    "batch": [5, 10, 32, 64],
    "epochs": [10, 25, 50, 100],
    "layers": [1, 2, 3, 4],
    "neurons": [6, 12, 24, 48],
    "init": ["uniform", "xavier", "he", "lecun"],
    "activation": ["softmax", "tanh", "sigmoid", "relu"],
    "learning_rate": [0.001, 0.01, 0.1, 0.2],
    "momentum": [0.0, 0.01, 0.0, 0.0],
    "optimizer": ["adam", "sgd", "adagrad", "adadelta"],
    "train_share": [0.5, 0.6, 0.7, 0.8],
    "pattern": [(6, 6, 6, 6), (6, 6, 12, 12), (12, 12, 6, 6), (12, 6, 12, 6)],
}
PLAN = np.array([[int(c) for c in r] for r in """
    42314412213 24321423314 23314241321 21412143234 31423321124 44222111333 41321342431 13412314423
    23431412132 22333111444 22444333111 14234213124 34143412321 21241431423 31234132241 43234321412
    34431241213 21124314342 24213342143 12132342314 13241143342 24132234431 12213423431 43342132124
    42143241132 13124431234 32241314234 44111333222 14342321241 23143124213 14423132412 34314124132
    11333444222 11111111111 43423213241 11444222333 41213234314 12321234143 32124143423 33222444111
    31342213412 33333333333 41132423143 44444444444 32412431342 22222222222 33111222444 42431124321
""".split()])


def settings(level):
    """Levels (1 to 4) of the 11 factors -> network settings and training share.

    Factors d and k both set the number of neurons. The first is taken as the size of a layer and the second as
    the pattern across layers, so layer i has neurons * pattern[i] / 6 neurons.
    """
    p = {k: v[i - 1] for (k, v), i in zip(LEVELS.items(), level)}
    hidden = tuple(p["neurons"] * p["pattern"][i] // 6 for i in range(p["layers"]))
    momentum = p["momentum"] if p["optimizer"] == "sgd" else 0.0
    return Settings(hidden, p["activation"], p["init"], p["optimizer"], p["learning_rate"], p["batch"], p["epochs"],
                    momentum), p["train_share"]


def signal_to_noise(accuracy):
    """Larger is better; accuracy has one row per trial and one column per repeat."""
    return -10 * np.log10(np.mean(1 / np.asarray(accuracy) ** 2, axis=1))


def main_effects(sn):
    """Mean S/N of every level: factors x 4."""
    return np.array([[sn[PLAN[:, k] == q].mean() for q in (1, 2, 3, 4)] for k in range(PLAN.shape[1])])


def best_levels(sn):
    return main_effects(sn).argmax(1) + 1
