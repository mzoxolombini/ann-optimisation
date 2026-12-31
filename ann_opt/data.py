"""UCI Taiwan credit card data (Section 5.6.1): one stratified 80/20 split, standardised on the training part."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
TARGET = "default.payment.next.month"
SPLIT_SEED = 8  # the seed of the original notebooks


def standardise(train, *others):
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd == 0, 1, sd)
    return [((x - mean) / sd).astype(np.float32) for x in (train, *others)]


def load(path=ROOT / "data" / "UCI_Credit_Card.csv"):
    """X_train, X_test, y_train, y_test. The test part is never used to tune anything."""
    d = pd.read_csv(path)
    y = d[TARGET].to_numpy(np.float32)
    x = d.drop(columns=["ID", TARGET]).to_numpy(float)
    a, b, ya, yb = train_test_split(x, y, test_size=0.2, random_state=SPLIT_SEED, stratify=y)
    a, b = standardise(a, b)
    return a, b, ya, yb


def validation_split(x, y, train_share, seed=0):
    """A split of the training part, for tuning."""
    a, b, ya, yb = train_test_split(x, y, train_size=train_share, random_state=seed, stratify=y)
    a, b = standardise(a, b)
    return a, b, ya, yb
