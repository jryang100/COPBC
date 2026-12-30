# COP-BC

*Conditional Orthogonal Projection with Boundary Correction for Fair Classification*

## Run

Use Python 3.8.15. From the project directory, install the dependencies and run COP-BC on COMPAS.

```sh
python -m pip install -r requirements.txt
python run.py
```

The default run is equivalent to

```sh
python run.py --dataset compas --mode single --split-seed 42 --training-seed 1
```

- `--dataset` selects a dataset from the table below. Use `all` to run every dataset supported by the selected mode.
- `--mode` selects a single sensitive attribute (`single`) or race–sex intersections (`joint`).
- `--split-seed` controls the 80/20 train/test split.
- `--training-seed` controls model initialization and training randomness.

For example, run the intersectional experiment on Adult or compare four methods on the same COMPAS split.

```sh
python run.py --dataset adult --mode joint
python run_baselines.py --dataset compas --method base cop bc-only cop-bc
```

In `run_baselines.py`, `--method` selects one or more methods. Omit it to run all available methods. `--model` selects logistic regression (`lr`, default) or a random forest on neural representations (`rf-encoder`) or preprocessed inputs (`rf-input`). Both forest options compare Base and COP-BC in single mode.

## Inputs

All six datasets are in [data/](data/).

| Dataset argument | Local input files                                                                                                          | Single attribute            |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| `compas`         | [propublica.csv](https://github.com/hanzhaoml/ICLR2020-CFair/blob/master/data/propublica.csv)                              | Race                        |
| `adult`          | [adult.data and adult.test](https://doi.org/10.24432/C5XW20)                                                               | Sex                         |
| `communities`    | [communities.data and communities.names](https://doi.org/10.24432/C53W3X)                                                  | `racepctblack`, cutoff 0.06 |
| `law`            | [law_school_clean.csv](https://github.com/tailequy/fairness_dataset/blob/main/experiments/data/law_school_clean.csv)       | Race                        |
| `meps`           | [MEPS19.csv](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-181) (2015, Panel 19) | Sex                         |
| `default_credit` | [default_credit_card_clients.csv](https://doi.org/10.24432/C55S3H)                                                         | Age, cutoff 30              |

Joint mode supports Adult, COMPAS, Law School and MEPS.

## Code

- `inputs.py` loads the data and fits preprocessing on the training rows.
- `run.py` trains the encoder and classifier and runs five-fold cross-fitting.
- `copbc.py` computes the projection and calibrates boundary correction using out-of-fold scores.
- `run_baselines.py` runs the comparison methods in [baselines/](baselines/).

## Results and figures

[results/](results/) contains the paper's per-run metrics and [figures/](figures/) contains the PDFs. To summarize the saved results without retraining, run

```sh
python -m pip install -r requirements-plot.txt
python plot_results.py --summary
```

`--summary` prints each method's mean and population standard deviation over 100 runs, followed by Fairea Good/Win coverage. Add `--dataset compas` to show only COMPAS.

To display Figure 2 or save all five figures as eight PDFs, run

```sh
python plot_results.py --figure 2
python plot_results.py --output-dir regenerated_figures
```

`--figure` selects one figure (1–5). `--output-dir` sets the PDF export folder. With no options, the script displays all figures.
