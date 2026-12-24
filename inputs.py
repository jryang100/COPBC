"""Read the six tabular inputs and fit preprocessing on training rows only."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Single sensitive attribute, protected group, favorable outcome.
TASKS = {
    "adult": ("sex", 0, 1),
    "compas": ("race", 1, 0),
    "communities": ("racepctblack", 0, 1),
    "law": ("race", 0, 1),
    "meps": ("sex", 0, 1),
    "default_credit": ("age30", 0, 0),
}
JOINT_TASKS = ("adult", "compas", "law", "meps")

ADULT_COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income',
]
MEPS_CATEGORICAL = [
    'REGION', 'SEX', 'RACE', 'MARRY', 'FTSTU', 'ACTDTY', 'HONRDC', 'RTHLTH',
    'MNHLTH', 'HIBPDX', 'CHDDX', 'ANGIDX', 'MIDX', 'OHRTDX', 'STRKDX',
    'EMPHDX', 'CHBRON', 'CHOLDX', 'CANCERDX', 'DIABDX', 'JTPAIN', 'ARTHDX',
    'ARTHTYPE', 'ASTHDX', 'ADHDADDX', 'PREGNT', 'WLKLIM', 'ACTLIM',
    'SOCLIM', 'COGLIM', 'DFHEAR42', 'DFSEE42', 'ADSMOK42', 'K6SUM42',
    'PHQ242', 'EMPST', 'POVCAT', 'INSCOV',
]


def build_preprocessor(frame):
    """Construct a fresh feature transformer for a raw feature frame."""
    categorical = frame.select_dtypes(include=['object']).columns.tolist()
    numeric = [column for column in frame if column not in categorical]
    transforms = []
    if numeric:
        transforms.append(('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), numeric))
    if categorical:
        transforms.append(('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transforms)


def preprocess_indices(frame, fit_index, apply_index):
    """Fit preprocessing on ``fit_index`` and transform two disjoint parts."""
    preprocessor = build_preprocessor(frame)
    x_fit = preprocessor.fit_transform(frame.iloc[fit_index]).astype(np.float32)
    x_apply = preprocessor.transform(frame.iloc[apply_index]).astype(np.float32)
    if not np.isfinite(x_fit).all() or not np.isfinite(x_apply).all():
        raise ValueError('non-finite preprocessed features')
    return x_fit, x_apply


def load_data(dataset, data):
    if dataset == 'adult':
        first = pd.read_csv(data / 'adult.data', names=ADULT_COLUMNS,
                            skipinitialspace=True, na_values='?')
        second = pd.read_csv(data / 'adult.test', names=ADULT_COLUMNS,
                             skipinitialspace=True, skiprows=1, na_values='?')
        frame = pd.concat([first, second], ignore_index=True)
        income = frame['income'].astype(str).str.strip().str.rstrip('.')
        y = (income == '>50K').to_numpy(np.int64)
        attrs = {
            'sex': (frame['sex'].astype(str).str.strip() == 'Male').to_numpy(np.int64),
            'race': (frame['race'].astype(str).str.strip() == 'White').to_numpy(np.int64),
        }
        x = frame.drop(columns=['income', 'sex', 'race'])
    elif dataset == 'compas':
        frame = pd.read_csv(data / 'propublica.csv')
        y = frame['Two_yr_Recidivism'].to_numpy(np.int64)
        attrs = {
            'sex': frame['Female'].to_numpy(np.int64),
            'race': frame['African_American'].to_numpy(np.int64),
        }
        # The other four race indicator columns are explicit race information.
        x = frame.drop(columns=['Two_yr_Recidivism', 'Female',
                                'African_American', 'Asian', 'Hispanic',
                                'Native_American', 'Other'])
    elif dataset == 'law':
        frame = pd.read_csv(data / 'law_school_clean.csv').dropna(
            subset=['pass_bar', 'male', 'race']).copy()
        y = frame['pass_bar'].astype(int).to_numpy(np.int64)
        attrs = {
            'sex': frame['male'].astype(int).to_numpy(np.int64),
            'race': (frame['race'].astype(str) == 'White').to_numpy(np.int64),
        }
        x = frame.drop(columns=['pass_bar', 'male', 'race'])
    elif dataset == 'meps':
        frame = pd.read_csv(data / 'MEPS19.csv', na_values=[-1, -9]).dropna(
            subset=['UTILIZATION', 'SEX', 'RACE']).copy()
        y = frame['UTILIZATION'].astype(int).to_numpy(np.int64)
        attrs = {
            'sex': (frame['SEX'].astype(float) == 1).to_numpy(np.int64),
            'race': (frame['RACE'].astype(str).str.strip() == 'White').to_numpy(np.int64),
        }
        x = frame.drop(columns=['UTILIZATION', 'SEX', 'RACE']).copy()
        for column in MEPS_CATEGORICAL:
            if column in x.columns:
                x[column] = x[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    elif dataset == 'communities':
        names = [line.split()[1] for line in (data / 'communities.names').open(
            encoding='utf-8', errors='ignore') if line.lower().startswith('@attribute ')]
        frame = pd.read_csv(data / 'communities.data', names=names, na_values='?')
        y = (pd.to_numeric(frame['ViolentCrimesPerPop']) <= 0.15).to_numpy(np.int64)
        raw_race = pd.to_numeric(frame['racepctblack'])
        attrs = {'racepctblack': np.where(raw_race >= 0.06, 0, 1).astype(np.int64)}
        x = frame.drop(columns=['ViolentCrimesPerPop', 'racepctblack',
                                'state', 'county', 'community', 'communityname', 'fold'])
        x = x.apply(pd.to_numeric, errors='coerce')
    elif dataset == "default_credit":
        columns = [
            "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
            "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
            "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
            "PAY_AMT4", "PAY_AMT5", "PAY_AMT6", "label",
        ]
        frame = pd.read_csv(
            data / "default_credit_card_clients.csv",
            skiprows=2,
            header=None,
            names=columns,
        )
        y = frame["label"].astype(int).to_numpy(np.int64)
        a = (frame["AGE"].astype(int) >= 30).astype(np.int64).to_numpy()
        x = frame.drop(columns=["label", "ID", "AGE", "SEX"])
        attrs = {"age30": a}
    else:
        raise ValueError(dataset)
    single = attrs[TASKS[dataset][0]]
    joint = 2 * attrs["race"] + attrs["sex"] if dataset in JOINT_TASKS else None
    return x, y, single, joint
