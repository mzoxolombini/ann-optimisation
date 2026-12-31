# Original notebooks (2022)

Kept as they were run, with their outputs. They cover the ANN only.

| File | Content |
|---|---|
| `01-ann-base.ipynb` | an ANN without tuning |
| `02-ann-grid-search.ipynb` | grid searches over architecture, batch size, epochs and learning rate |
| `taguchi/03-taguchi-trials.ipynb` | the 48 Taguchi trials |
| `taguchi/04-average-logs.ipynb`, `averages.xlsx` | mean of every log over its epochs |
| `taguchi/logs`, `taguchi/models`, `models.txt` | log, saved model and settings of every trial |

The paths inside the notebooks point to the computer they were run on. `requirements.txt` has the package versions of that time.

Known problems of `03-taguchi-trials.ipynb`, fixed in `ann_opt/taguchi.py`:

- The learning rate of a trial is never used. The optimiser is passed to Keras by name, so every trial ran with the default rate.
- The combination of neurons per layer is read but never used.
- The split factor is passed as `validation_split`, so 0.8 trains on 20% of the training data, not 80%.
- Momentum isn't in the plan, which has 10 factors. The dissertation has 11.
