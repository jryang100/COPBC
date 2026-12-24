"""Run one COP-BC experiment on local data. All output goes to stdout."""
import argparse
import os
from pathlib import Path
import random

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from copbc import calibrate, fit_cop, metrics, predict, project, radius
from inputs import JOINT_TASKS, TASKS, load_data, preprocess_indices


def fit_encoder(x, y, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    encoder = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 50), torch.nn.ReLU())
    model = torch.nn.Sequential(encoder, torch.nn.Linear(50, 2))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    features, labels = torch.from_numpy(x), torch.from_numpy(y)

    def batch(indices):
        ids = torch.as_tensor(indices, dtype=torch.long)
        return features.index_select(0, ids), labels.index_select(0, ids)

    batches = torch.utils.data.DataLoader(
        range(len(y)), batch_size=256, shuffle=True, collate_fn=batch,
        generator=torch.Generator().manual_seed(seed))
    for _ in range(30):
        for xb, yb in batches:
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return encoder.eval()


def fit_scores(frame, y, group, train, held, seed, joint):
    """Fit every stage on train and return class-1 probabilities."""
    x, xh = preprocess_indices(frame, train, held)
    encoder = fit_encoder(x, y[train], seed)
    with torch.no_grad():
        z = encoder(torch.from_numpy(x)).numpy()
        zh = encoder(torch.from_numpy(xh)).numpy()
    cop = fit_cop(z, y[train], group[train], joint)
    projected = project(z, cop)
    head = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
    head.fit(projected, y[train])
    return head.predict_proba(projected)[:, 1], head.predict_proba(project(zh, cop))[:, 1]


def run(dataset, data_dir, joint=False, split_seed=42, training_seed=1):
    frame, y, single, intersection = load_data(dataset, data_dir)
    if joint and intersection is None:
        raise ValueError(f"{dataset} has no race-by-sex grouping.")
    group = intersection if joint else single
    # Both modes share the outer partition whenever race and sex are available.
    strata = 4*y + intersection if intersection is not None else 2*y + single
    train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                   stratify=strata, random_state=split_seed)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_strata = (4 if joint else 2) * y[train] + group[train]
    oof = np.full(len(train), np.nan)
    for fit, held in folds.split(train, fold_strata):
        _, oof[held] = fit_scores(frame, y, group, train[fit], train[held],
                                  training_seed, joint)
    _, protected, favorable = TASKS[dataset]
    q, targets = calibrate(oof, y[train], group[train], protected, favorable, joint)
    train_scores, test_scores = fit_scores(frame, y, group, train, test, training_seed, joint)
    width = radius(train_scores, q)
    pred = predict(test_scores, group[test], width, targets)
    return q, metrics(pred, y[test], group[test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(TASKS) + ["all"], default="compas")
    parser.add_argument("--mode", choices=["single", "joint"], default="single")
    parser.add_argument("--split-seed", "--split_seed", type=int, default=42)
    parser.add_argument("--training-seed", "--training_seed", "--train-seed",
                        "--model-seed", type=int, default=1)
    here = Path(__file__).resolve().parent
    local = here / "data"
    if not local.is_dir() and (here.parent / "data").is_dir():
        local = here.parent / "data"
    parser.add_argument("--data-dir", type=Path, default=local)
    args = parser.parse_args()
    joint = args.mode == "joint"
    available = JOINT_TASKS if joint else TASKS
    if args.dataset != "all" and args.dataset not in available:
        parser.error("Joint mode supports adult, compas, law and meps.")
    if not all(0 <= i < 2**32 for i in (args.split_seed, args.training_seed)):
        parser.error("Seeds must be integers between 0 and 4294967295.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in (available if args.dataset == "all" else [args.dataset]):
            try:
                q, values = run(name, args.data_dir, joint, args.split_seed, args.training_seed)
            except FileNotFoundError as error:
                parser.error(f"Missing input: {error.filename}. See README.md or set --data-dir.")
            print(f"COP-BC {name} {args.mode} split_seed={args.split_seed} "
                  f"training_seed={args.training_seed} q={q:.2%}", flush=True)
            print("  ".join(f"{k}={v:.2%}" for k, v in values.items()), flush=True)


if __name__ == "__main__":
    main()
