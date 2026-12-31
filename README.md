# Bio-inspired optimisation of an ANN for credit card default

Code for the MIT (Big Data Science) dissertation *Bio-inspired Approach to Optimization of an Artificial Neural Network for Credit Card Default*, Mzoxolo Mbini, University of Pretoria.

An ANN predicts which clients will default next month. Its baseline is designed with the Taguchi method and compared with four bio-inspired versions:

| Method | Chapter | What is optimised |
|---|---|---|
| ANN | 6 | 11 settings, with a Taguchi L48 design; trained by backpropagation |
| PSO-ANN | 7 | the weights, with particle swarm optimisation |
| GE-ANN | 8 | 6 settings, with grammatical evolution; trained by backpropagation |
| DE-ANN | 9 | the weights, with differential evolution |
| PSO-DE-ANN | 10 | the weights, with a hybrid of both |

C4.5 and a random forest are the reference methods.

> **Status.** The original code of everything except the ANN is no longer available. `ann_opt` is a reimplementation from the text, and its results don't reproduce the figures of the dissertation. See [`docs/dissertation.md`](docs/dissertation.md).

## Results

UCI Taiwan data, 6,000 held-out clients, mean of 25 seeds. Predicting "no default" for everyone gives 77.88%.

| Method | Accuracy (%) | F1 (%) | Sensitivity (%) | Kappa |
|---|---|---|---|---|
| ANN | 81.35 | 42.78 | 31.53 | 0.333 |
| PSO-ANN | 80.17 | 37.62 | 27.13 | 0.279 |
| GE-ANN | 81.58 | 45.35 | 34.62 | 0.356 |
| DE-ANN | 75.27 | 20.68 | 16.58 | 0.099 |
| PSO-DE-ANN | 80.39 | 39.05 | 28.48 | 0.293 |
| C4.5 | 81.42 | 45.53 | 35.12 | 0.355 |
| Random Forest | 81.46 | 45.70 | 35.27 | 0.357 |

GE-ANN has the highest accuracy. The hybrid is better than PSO and DE alone, but worse than the ANN trained by backpropagation. All seven metrics, the training results and the tests are in [`docs/results.md`](docs/results.md).

## Run

```bash
pip install -r requirements.txt
python -m pytest
python -m ann_opt.run            # everything, about 35 minutes on two cores
python -m ann_opt.run pso report # some steps
```

## Layout

```
ann_opt/     the methods and the experiments
data/        the UCI data
docs/        results, and how the code relates to the dissertation
original/    the notebooks, logs and models of 2022 (ANN only)
results/     every run, the summaries and the convergence curves
tests/
```
