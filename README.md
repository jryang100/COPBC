# COP-BC

Jingran Yang, Lingfeng Zhang and Min Zhang  
*Conditional Orthogonal Projection with Boundary Correction for Fair Classification*

## Run

Use Python 3.8.15 with the pinned CPU training environment. From this directory:

```sh
python -m pip install -r requirements.txt
python run.py
```

The default is equivalent to:

```sh
python run.py --dataset compas --mode single --split-seed 42 --training-seed 1
```

For other tasks, supply a directory of prepared files:

```sh
python run.py --dataset adult --mode joint --data-dir /path/to/data
python run.py --dataset all --mode single --data-dir /path/to/data
python run.py --dataset all --mode joint --data-dir /path/to/data
```

## Inputs

Place only the required files in `data/` next to `run.py`, or pass `--data-dir`.
If the local folder is absent the script also checks the parent directory for `data/`.
Preserve the original row order. No files are downloaded automatically.

| Dataset argument | Local input files                                                                                                                                                                                              | Single attribute                     |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| compas           | [propublica.csv](https://github.com/hanzhaoml/ICLR2020-CFair/blob/master/data/propublica.csv) (prepared 6,172-row file)                                                                                        | Race                                 |
| adult            | [adult.data and adult.test](https://archive.ics.uci.edu/dataset/2/adult)                                                                                                                                       | Sex                                  |
| communities      | [communities.data and communities.names](https://archive.ics.uci.edu/dataset/183/communities+and+crime)                                                                                                        | Normalized racepctblack, cutoff 0.06 |
| law              | [law_school_clean.csv](https://github.com/tailequy/fairness_dataset/blob/main/experiments/data/law_school_clean.csv)                                                                                           | Race                                 |
| meps             | MEPS19.csv, prepared [2015 Panel 19](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-181) file with 15,830 rows, SEX, RACE and binary UTILIZATION (at least 10 visits) | Sex                                  |
| default_credit   | [default_credit_card_clients.csv](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)                                                                                                      | Age, cutoff 30                       |

Joint mode uses race and sex for Adult, COMPAS, Law School and MEPS.

## Code

- `inputs.py` loads features, labels and group membership and fits preprocessing on the relevant training rows.
- `run.py` uses an 80/20 stratified split, a 50-unit ReLU encoder and a logistic head. Five-fold cross-fitting refits all stages within each fold.
- `copbc.py` estimates the projection, chooses boundary coverage on out-of-fold scores and applies the correction using the radius from the final training scores.
