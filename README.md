# COP-BC

*Conditional Orthogonal Projection with Boundary Correction for Fair Classification*

## Run

Use Python 3.8.15. From the project directory, install the dependencies and run COP-BC on COMPAS with a single sensitive attribute.

```sh
python -m pip install -r requirements.txt
python run.py
```

- `--dataset` selects a dataset from the table below. Use `all` to run every dataset supported by the selected mode.
- `--mode` selects a single sensitive attribute (`single`) or race–sex intersections (`joint`).
- `--split-seed` controls the 80/20 train/test split.
- `--training-seed` controls model initialization and training randomness.

Run the intersectional experiment on Adult or compare the two components and the full method with Base on the same COMPAS split.

```sh
python run.py --dataset adult --mode joint
python run_baselines.py --dataset compas --method base cop bc-only cop-bc
```

In `run_baselines.py`, use `--method` to select one or more methods. Omit it to run all methods supported by the chosen mode and model. The default model uses logistic regression (`lr`) on neural representations.

Compare COV, GSTAR and the five controlled variants on COMPAS.

```sh
python run_baselines.py --dataset compas --method cov gstar c-leace c-leace-bc constrained-lr group-thresholds group-widths
```

Both random forest options compare Base and COP-BC in single mode. `rf-encoder` uses frozen neural representations. `rf-input` uses preprocessed input features directly, with COP fitted in that feature space for COP-BC.

```sh
python run_baselines.py --dataset compas --model rf-encoder
python run_baselines.py --dataset compas --model rf-input
```

## Inputs

All six datasets are in [data/](data/). Joint mode supports Adult, COMPAS, Law School and MEPS.

| Dataset argument | Local input files                                                                                                          | Single attribute            |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| `compas`         | [propublica.csv](https://github.com/hanzhaoml/ICLR2020-CFair/blob/master/data/propublica.csv)                              | Race                        |
| `adult`          | [adult.data and adult.test](https://doi.org/10.24432/C5XW20)                                                               | Sex                         |
| `communities`    | [communities.data and communities.names](https://doi.org/10.24432/C53W3X)                                                  | `racepctblack`, cutoff 0.06 |
| `law`            | [law_school_clean.csv](https://github.com/tailequy/fairness_dataset/blob/main/experiments/data/law_school_clean.csv)       | Race                        |
| `meps`           | [MEPS19.csv](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-181) (2015, Panel 19) | Sex                         |
| `default_credit` | [default_credit_card_clients.csv](https://doi.org/10.24432/C55S3H)                                                         | Age, cutoff 30              |

## Code

- `inputs.py` loads the data and fits preprocessing on the training rows.
- `run.py` trains the encoder and classifier and runs five-fold cross-fitting.
- `copbc.py` computes the projection and calibrates boundary correction using out-of-fold scores.
- `run_baselines.py` runs the comparison methods in [baselines/](baselines/).
- [baselines/postprocessing.py](baselines/postprocessing.py) implements COV and GSTAR. [baselines/leace.py](baselines/leace.py) includes C-LEACE. [baselines/controls.py](baselines/controls.py) implements constrained logistic regression, group-specific thresholds and group-specific boundary widths.
- `plot_results.py` provides the command-line interface for summaries, tables and figures. `paper_tables.py` computes the table entries.

## Results and figures

The 13 CSV files in [results/](results/) contain per-run metrics and supporting data. The original PDFs are in [figures/](figures/). To use the saved results, install the analysis dependencies and run the following commands from the project directory.

```sh
python -m pip install -r requirements-plot.txt
python plot_results.py --summary
python plot_results.py --table all --output-dir tables_out
python plot_results.py --figure all --output-dir figures_out
```

### Tables

Choose a topic with `--table`. By default, the script prints the table. Add `--output-dir` to save it as CSV.

```sh
python plot_results.py --table forests --dataset compas
python plot_results.py --table controls
python plot_results.py --table sensitivity --dataset communities
python plot_results.py --table radius-transfer
python plot_results.py --table ranks --output-dir tables_out
```

| `--table`                          | Output                                                                                                                        |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `datasets`, `cell-counts`          | Dataset statistics and group–label counts from `counts.csv`                                                                   |
| `performance`, `joint-performance` | Single-attribute and intersectional results                                                                                   |
| `coverage`, `joint-coverage`       | Fairea Good/Win coverage in each setting                                                                                      |
| `controls`                         | Five controlled variants alongside COP, BC-only and COP-BC                                                                    |
| `forests`                          | Random forests with and without a neural encoder                                                                              |
| `group-sensitivity`                | Intersectional DP gaps under equal and group-size weighting, using `weighted_dp.csv` and the dataset files                    |
| `ranks`                            | Fixed and adaptive projection ranks from `ranks.csv`, exported separately                                                     |
| `overlap`                          | Class-mean overlap from `projection.csv` and accuracy changes by stage                                                        |
| `distances`                        | Within-label group-mean distances on test data from `distances.csv`                                                           |
| `sensitivity`                      | BC budget and coverage cap, loss quantiles and violations from `calibration.csv`                                              |
| `violations`, `radius-transfer`    | Constraint violations by dataset and a comparison of OOF calibration and two deployment strategies from `radius_transfer.csv` |

The table filter `--dataset` works with `performance`, `joint-performance`, `controls`, `forests` and `sensitivity`. Accuracy and rates are percentages. Gaps and accuracy changes are in percentage points (pp). BC changes are measured relative to COP alone.

### Figures

```sh
python plot_results.py --figure single-pareto --dataset compas
python plot_results.py --figure stability --output-dir figures_out
```

| `--figure`                      | Output                                                            |
| ------------------------------- | ----------------------------------------------------------------- |
| `motivation`                    | Group-mean directions and projection outcomes                     |
| `single-pareto`, `joint-pareto` | Accuracy–fairness trade-offs and Pareto frontiers in each setting |
| `stability`                     | COP subspace stability and class-mean overlap                     |
| `sensitivity`                   | Sensitivity to the BC accuracy-loss budget and coverage cap       |

Both Pareto plots accept `--dataset`. With no arguments, `python plot_results.py` displays all figures.
