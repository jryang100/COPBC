"""Run baselines compared with COP-BC."""
import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from inputs import TASKS, JOINT_TASKS, load_data, preprocess_indices
from copbc import fit_cop, project, calibrate, radius, predict, metrics
from baselines import controls, fair_smote, leace
from baselines.neural import cfair_predict, encode
from baselines.postprocessing import cov_predict, gstar_predict
from baselines.rnf import rnf_predict

SINGLE = ('base', 'fair-smote', 'rnf', 'leace', 'cfair', 'cov', 'gstar',
          'cop', 'bc-only', 'cop-bc', 'c-leace', 'c-leace-bc',
          'constrained-lr', 'group-thresholds', 'group-widths')
JOINT = ('base', 'fair-smote', 'leace-joint', 'cop-bc')
FOREST = ('base', 'cop-bc')
# Training score source for each OOF-calibrated method.
OOF = {'bc-only': 'base', 'cop-bc': 'cop', 'c-leace-bc': 'c-leace',
       'group-thresholds': 'cop', 'group-widths': 'cop'}


def scores(train, y, test, seed, model):
    if model == 'lr':
        clf = LogisticRegression(C=1, solver='lbfgs', max_iter=2000, random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=64, max_depth=12, min_samples_leaf=5,
                                     max_features='sqrt', bootstrap=True, max_samples=0.5,
                                     n_jobs=1, random_state=seed)
    clf.fit(train, y)
    return clf.predict_proba(train)[:, 1], clf.predict_proba(test)[:, 1]


def fit(x, y, g, xt, gt, seed, model, joint, methods, sources):
    """Fit the requested models. Neither test nor held-out labels enter this function."""
    pred, prob = {}, {}
    if 'fair-smote' in methods:
        sx, sy, sg = fair_smote.oversample(x, y, g, seed)
        filter_fn = fair_smote.joint_filter if joint else fair_smote.situation_filter
        fx, fy = filter_fn(sx, sy, sg, seed)
        left, right, _ = encode(fx, fy, xt, seed)
        pred['fair-smote'] = scores(left, fy, right, seed, 'lr')[1] >= 0.5
    if 'cfair' in methods:
        pred['cfair'] = cfair_predict(x, y, g, xt, seed)
    if not sources and not methods.difference({'fair-smote', 'cfair'}):
        return pred, prob

    if model == 'rf-input':
        z, h = x, xt
    else:
        z, h, teacher = encode(x, y, xt, seed)
    if 'rnf' in methods:
        pred['rnf'] = rnf_predict(z, y, g, teacher, h, seed)
    if 'base' in sources or methods.intersection({'base', 'cov', 'gstar'}):
        train, test = prob['base'] = scores(z, y, h, seed, model)
        if 'cov' in methods:
            pred['cov'] = cov_predict(test, gt)
        if 'gstar' in methods:
            pred['gstar'] = gstar_predict(train, y, g, test, gt)
    if 'cop' in sources or methods.intersection({'cop', 'constrained-lr'}):
        projection = fit_cop(z, y, g, joint)
        if 'constrained-lr' in methods:
            pred['constrained-lr'] = controls.constrained_lr(z, y, h, projection[1])
        if 'cop' in sources or 'cop' in methods:
            prob['cop'] = scores(project(z, projection), y, project(h, projection), seed, model)
    for name in ('leace', 'leace-joint', 'c-leace'):
        if name in methods or name in sources:
            concept = leace.conditional_concept(y, g) if name == 'c-leace' else g
            eraser = leace.fit_leace(z, concept)
            prob[name] = scores(eraser.transform(z), y, eraser.transform(h), seed, model)
    for name in methods.intersection(prob):
        pred[name] = prob[name][1] >= 0.5
    return pred, prob


def run(dataset, data_dir, methods, model='lr', joint=False, split_seed=42, training_seed=1):
    frame, y, single, intersection = load_data(dataset, data_dir)
    g = intersection if joint else single
    strata = 4*y + intersection if intersection is not None else 2*y + single
    train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                   stratify=strata, random_state=split_seed)
    yt, group, gt = y[train], g[train], g[test]
    protected, favorable = TASKS[dataset][1:]
    sources = {OOF[m] for m in methods if m in OOF}
    oof = {name: np.full(len(train), np.nan) for name in sources}
    if sources:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for it, iv in folds.split(train, (4 if joint else 2)*yt + group):
            x, xv = preprocess_indices(frame, train[it], train[iv])
            _, probs = fit(x, yt[it], group[it], xv, group[iv], training_seed,
                           model, joint, set(), sources)
            for name in sources:
                oof[name][iv] = probs[name][1]
        if not all(np.isfinite(arr).all() for arr in oof.values()):
            raise ValueError('Incomplete out-of-fold scores.')

    x, xt = preprocess_indices(frame, train, test)
    pred, probs = fit(x, yt, group, xt, gt, training_seed, model, joint, set(methods), sources)
    for method in methods:
        if method not in OOF:
            continue
        name = OOF[method]
        tr, te = probs[name]
        if method == 'group-thresholds':
            pred[method] = controls.group_thresholds(oof[name], yt, group, te, gt)
        elif method == 'group-widths':
            pred[method] = controls.group_widths(oof[name], yt, group, tr, te, gt,
                                                 protected, favorable)
        else:
            q, targets = calibrate(oof[name], yt, group, protected, favorable, joint)
            pred[method] = predict(te, gt, radius(tr, q), targets)
    return {name: pred[name] for name in methods}, y[test], gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=list(TASKS) + ['all'], default='compas')
    parser.add_argument('--mode', choices=['single', 'joint'], default='single')
    parser.add_argument('--model', choices=['lr', 'rf-encoder', 'rf-input'], default='lr')
    parser.add_argument('--method', nargs='+', choices=list(SINGLE) + ['leace-joint', 'all'],
                        default=['all'])
    parser.add_argument('--split-seed', '--split_seed', type=int, default=42)
    parser.add_argument('--training-seed', '--training_seed', '--train-seed', '--model-seed',
                        type=int, default=1)
    here = Path(__file__).resolve().parent
    data = here / 'data'
    if not data.is_dir() and (here.parent / 'data').is_dir():
        data = here.parent / 'data'
    parser.add_argument('--data-dir', type=Path, default=data)
    args = parser.parse_args()
    joint = args.mode == 'joint'
    if joint and args.model != 'lr':
        parser.error('Random forest comparisons are single-attribute only.')
    if joint and args.dataset != 'all' and args.dataset not in JOINT_TASKS:
        parser.error('Joint mode supports adult, compas, law and meps.')
    if not all(0 <= s < 2**32 for s in (args.split_seed, args.training_seed)):
        parser.error('Both seeds must be integers between 0 and 4294967295.')
    allowed = JOINT if joint else SINGLE if args.model == 'lr' else FOREST
    methods = allowed if args.method == ['all'] else list(dict.fromkeys(args.method))
    if set(methods).difference(allowed):
        parser.error('Valid methods for this configuration: ' + ', '.join(allowed))
    datasets = JOINT_TASKS if joint else TASKS
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for d in (datasets if args.dataset == 'all' else [args.dataset]):
            print(f'{d} {args.mode} {args.model} split_seed={args.split_seed} '
                  f'training_seed={args.training_seed}', flush=True)
            try:
                pred, y, g = run(d, args.data_dir, methods, args.model, joint,
                                 args.split_seed, args.training_seed)
            except FileNotFoundError as error:
                parser.error(f'Missing input: {error.filename}. See the Inputs section of README.md.')
            print('method              acc(%)   DP(pp)   EO(pp)  AOD(pp)   WG(%)   WC(%)  FPR(pp)')
            for name, labels in pred.items():
                values = metrics(labels, y, g)
                print(f'{name:18}' + ''.join(f'{100*v:8.2f}' for v in values.values()))


if __name__ == '__main__':
    main()
