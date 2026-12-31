"""The seven measures of Chapter 11. Default (1) is the positive class; the threshold is 0.5."""
import numpy as np

NAMES = ["accuracy", "f1", "specificity", "sensitivity", "loss", "precision", "kappa"]


def log_loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(y, p):
    y, hat = np.asarray(y) > 0.5, np.asarray(p) > 0.5
    tp, tn = int((y & hat).sum()), int((~y & ~hat).sum())
    fp, fn = int((~y & hat).sum()), int((y & ~hat).sum())
    n = tp + tn + fp + fn

    def ratio(a, b):
        return a / b if b else 0.0

    acc = (tp + tn) / n
    chance = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    return {"accuracy": acc, "f1": ratio(2 * tp, 2 * tp + fp + fn), "specificity": ratio(tn, tn + fp),
            "sensitivity": ratio(tp, tp + fn), "loss": log_loss(y, p), "precision": ratio(tp, tp + fp),
            "kappa": ratio(acc - chance, 1 - chance)}
