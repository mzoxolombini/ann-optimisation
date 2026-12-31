# How this code relates to the dissertation

*Bio-inspired Approach to Optimization of an Artificial Neural Network for Credit Card Default.*

**The code in `ann_opt` is a reimplementation.** The original code of PSO-ANN, GE-ANN, DE-ANN, PSO-DE-ANN, C4.5 and the random forest is no longer available, so these methods were written again in January 2027 from the text. The original ANN notebooks are in `original/`.

**Its results don't reproduce Chapter 11.** On the UCI test set the dissertation reports accuracies of 94.33% for the ANN and 95.42% for PSO-DE-ANN. This code gives 81.35% and 80.39%. The original notebooks also give about 82%. The conclusion that the hybrid beats the ANN isn't reproduced either. See [`results.md`](results.md).

## Where each part is

| Chapter | Content | Code |
|---|---|---|
| 5 | data, metrics, C4.5, random forest | `data.py`, `metrics.py`, `run.py` |
| 6 | ANN and Taguchi L48(4^11) | `network.py`, `taguchi.py` |
| 7 | PSO-ANN | `swarm.pso` |
| 3 and 8 | GE-ANN | `grammar.py` |
| 9 | DE-ANN | `swarm.de` |
| 10 | PSO-DE-ANN | `swarm.pso_de` |
| 11 | runs, tables, t-tests | `run.py`, `results/` |

## Settings taken from the text

- **Taguchi:** the plan of Table 6.2 with the levels of Table 6.1. The plan is orthogonal (tested).
- **PSO:** 25 particles, c1 = 1.5, c2 = 1, w = 0.6; layers of 256, 128, 64 and 64 neurons, ReLU, He uniform.
- **GE:** population 50, tournament 5, crossover 0.20, mutation 0.025, fitness MSE.
- **DE:** population 20, F = 0.5, CR = 0.5. **Hybrid:** population 20, with the PSO constants above.
- **C4.5 and random forest:** the settings of Sections 5.6.3 and 5.6.4. The tree is the CART tree of scikit-learn with entropy, not C4.5 itself.
- **Runs:** 25, as in the t-tests of Chapter 11. Section 5.5 says 30.

## Choices the text leaves open

- **Iterations:** 100 for PSO, DE and the hybrid; 10 generations for GE. The text gives no numbers for its runs.
- **Fitness of the weight searches:** cross-entropy on 5,000 training records, drawn once per run, to keep the run time down.
- **Architecture of DE-ANN and PSO-DE-ANN:** the one of Chapter 7, since Chapters 9 and 10 give none.
- **Grammar:** the one of Section 3.3.2. Appendix B has another, smaller one, with 5 epochs and a learning rate of 0.2 only.
- **Settings outside the grammar:** GE-ANN uses plain SGD and the batch size of the Taguchi baseline. Every sentence is scored once, with one seed, and the 25 searches share the scores.
- **Neurons:** the Taguchi plan has two factors for them. Here one sets the size and the other the pattern across layers.
- **Training share:** 0.5, 0.6, 0.7 and 0.8 as in Table 6.1. The text of Section 6.2.1 says 50, 66, 75 and 80%.
- **Crossover of DE:** the standard binomial form. The equation in Chapter 3 mixes in the wrong vector.
- **Normalisation:** mean 0 and standard deviation 1 for every method. Section 3.4 scales to [-1, 1] and Chapter 9 uses the normal distribution.

## Not covered

SA_Bank is confidential and wasn't used, so none of its tables were checked.
