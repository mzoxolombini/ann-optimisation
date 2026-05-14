# ANN Hyperparameter Optimisation using the Taguchi Method

A project that trains an Artificial Neural Network (ANN) on the **UCI Default of Credit Card Clients** dataset and systematically tunes its hyperparameters using **Taguchi orthogonal arrays**. The Taguchi method reduces the number of required experiments while still identifying near-optimal hyperparameter combinations, making the search far more efficient than a brute-force grid search.

---

## Project Structure

```
ann-optimisation/
├── ann-base.ipynb                                              # Baseline ANN model (no tuning)
├── ann-hyperparameter-tuning.ipynb                            # Hyperparameter tuning experiments
├── 1.0 Artificial Neural Network - Hyperparameter Tuning      # Taguchi mapping applied to ANN
│       V6 Taguchi Mapping.ipynb
├── Consolidate and Average.ipynb                              # Aggregates results across all runs
│
├── UCI_Credit_Card.csv                                        # Dataset (UCI Credit Card default)
├── training-data.xlsx                                         # Pre-processed training data
├── experiment-data.xlsx                                       # Supplementary experiment data
├── ANN Taguchi Results.xlsx                                   # Summary of Taguchi experiment results
│
├── logs/                                                      # Per-experiment training logs (log0.csv – log47.csv)
├── Taguchi results/                                           # Saved Taguchi output artefacts
│
└── requirements.txt                                           # Python dependencies
```

---

## Requirements

Install all dependencies with:

```bash
pip install -r requirements.txt
```

Key libraries: TensorFlow / Keras, scikit-learn, pandas, NumPy, matplotlib, seaborn, scipy, joblib.

---

## How to Run

Run the notebooks **in the following order**:

1. **`ann-base.ipynb`** — establishes a baseline ANN model on the UCI Credit Card dataset.
2. **`ann-hyperparameter-tuning.ipynb`** — explores hyperparameter combinations using the Taguchi orthogonal array design.
3. **`1.0 Artificial Neural Network - Hyperparameter Tuning V6 Taguchi Mapping.ipynb`** — maps the Taguchi factor levels to ANN hyperparameters and evaluates each configuration.
4. **`Consolidate and Average.ipynb`** — collects the per-run logs from `logs/` and computes aggregate metrics to identify the optimal hyperparameter set.

---

## Dataset

**UCI Default of Credit Card Clients** (`UCI_Credit_Card.csv`)

- 30 000 records of credit card clients in Taiwan.
- Target variable: whether the client defaulted on payment in the following month.
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
