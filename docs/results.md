# Results on the UCI Taiwan data

Produced by `python -m ann_opt.run`. Test set: the same 6,000 held-out clients for every method. Mean of 25 seeds, in %, except loss and kappa. Default is the positive class.

Predicting "no default" for everyone gives an accuracy of 77.88%, so accuracy alone says little here.

## Test set

| Metric | ANN | PSO-ANN | GE-ANN | DE-ANN | PSO-DE-ANN | C4.5 | Random Forest |
|---|---|---|---|---|---|---|---|
| Accuracy | 81.35 ± 0.18 | 80.17 ± 0.42 | 81.58 ± 0.26 | 75.27 ± 2.34 | 80.39 ± 0.32 | 81.42 ± 0.00 | 81.46 ± 0.08 |
| F1 score | 42.78 ± 0.77 | 37.62 ± 2.74 | 45.35 ± 1.80 | 20.68 ± 11.35 | 39.05 ± 2.43 | 45.53 ± 0.00 | 45.70 ± 0.26 |
| Specificity | 95.49 ± 0.19 | 95.23 ± 0.57 | 94.91 ± 0.65 | 91.93 ± 5.90 | 95.13 ± 0.58 | 94.56 ± 0.00 | 94.58 ± 0.09 |
| Sensitivity | 31.53 ± 0.77 | 27.13 ± 2.77 | 34.62 ± 2.30 | 16.58 ± 11.53 | 28.48 ± 2.63 | 35.12 ± 0.00 | 35.27 ± 0.27 |
| Loss (cross-entropy) | 0.4502 ± 0.0018 | 0.4918 ± 0.0062 | 0.4402 ± 0.0026 | 0.5746 ± 0.0156 | 0.4859 ± 0.0046 | 0.4490 ± 0.0000 | 0.4385 ± 0.0005 |
| Precision | 66.52 ± 0.90 | 61.79 ± 1.97 | 66.01 ± 1.83 | 36.06 ± 6.91 | 62.49 ± 1.58 | 64.72 ± 0.00 | 64.87 ± 0.37 |
| Kappa | 0.3329 ± 0.0078 | 0.2794 ± 0.0250 | 0.3556 ± 0.0156 | 0.0989 ± 0.0662 | 0.2929 ± 0.0215 | 0.3549 ± 0.0000 | 0.3568 ± 0.0028 |

± is the standard deviation over the seeds. C4.5 gives the same tree with every seed.

## Training set

| Metric | ANN | PSO-ANN | GE-ANN | DE-ANN | PSO-DE-ANN | C4.5 | Random Forest |
|---|---|---|---|---|---|---|---|
| Accuracy | 81.97 | 80.67 | 82.26 | 75.45 | 80.94 | 82.37 | 88.51 |
| F1 score | 45.49 | 39.56 | 48.02 | 21.48 | 41.25 | 48.63 | 66.93 |
| Specificity | 95.60 | 95.44 | 95.09 | 91.95 | 95.31 | 95.05 | 98.73 |
| Sensitivity | 34.00 | 28.68 | 37.11 | 17.38 | 30.33 | 37.73 | 52.54 |
| Loss (cross-entropy) | 0.4375 | 0.4883 | 0.4244 | 0.5739 | 0.4796 | 0.4351 | 0.2665 |
| Precision | 68.70 | 64.14 | 68.33 | 36.67 | 64.81 | 68.39 | 92.15 |
| Kappa | 0.3613 | 0.3003 | 0.3845 | 0.1074 | 0.3163 | 0.3904 | 0.6060 |

## Is the hybrid better?

| Comparison | Difference in accuracy (points) | t | p |
|---|---|---|---|
| PSO-DE-ANN vs ANN | -0.95 | -12.83 | < 0.001 |
| PSO-DE-ANN vs PSO-ANN | +0.22 | 2.10 | 0.041 |
| PSO-DE-ANN vs GE-ANN | -1.19 | -14.16 | < 0.001 |
| PSO-DE-ANN vs DE-ANN | +5.12 | 10.83 | < 0.001 |
| PSO-DE-ANN vs C4.5 | -1.02 | -15.79 | < 0.001 |
| PSO-DE-ANN vs Random Forest | -1.07 | -15.99 | < 0.001 |

Welch's two-tailed t-test on the test accuracy of the 25 seeds, not corrected for the six comparisons. It covers the randomness of the methods on one split of the data, not a change of split.

- **PSO-DE-ANN is worse than the Taguchi ANN** trained with backpropagation. It is slightly better than PSO-ANN and much better than DE-ANN.
- **GE-ANN has the highest mean accuracy.** It tunes the settings and still trains by backpropagation. Tuning helps here; replacing backpropagation doesn't.
- **DE-ANN is below the 77.88%** of the constant prediction.
- **More iterations don't change this.** With 500 iterations instead of 100, and 6 seeds, PSO-DE-ANN reaches 80.50% (`runs_pso_de_500.csv`).

## Taguchi design of the baseline

Mean of 3 repeats per trial, on validation data taken from the training set. Accuracy over the 48 trials: 67.52 to 82.01%.

| Factor | Best level | Value |
|---|---|---|
| Batch size | 2 | 10 |
| Epochs | 4 | 100 |
| Hidden layers | 1 | 1 |
| Neurons per hidden layer | 1 | 6 |
| Weight initialisation | 3 | he |
| Activation | 4 | relu |
| Learning rate | 2 | 0.01 |
| Momentum | 1 | 0.0 |
| Optimiser | 3 | adagrad |
| Training share | 2 | 0.6 |
| Combination of neurons | 3 | (12, 12, 6, 6) |

Levels are chosen by the mean signal-to-noise ratio (larger is better). With one hidden layer, neurons 6 and combination (12, 12, 6, 6) give 12 neurons.

## Grammatical evolution

10 of the 25 searches found the best of the 324 sentences of the grammar, and all of them ended in the best 6 (`ge_best.csv`).
