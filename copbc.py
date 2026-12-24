"""Conditional Orthogonal Projection with Boundary Correction for Fair Classification.
Jingran Yang, Lingfeng Zhang and Min Zhang.
"""
import numpy as np


def fit_cop(z, y, group, joint=False):
    """Fit a centered projection on training representations."""
    z = np.asarray(z, dtype=np.float64)
    directions = []
    for label in (0, 1):
        mask = y == label
        if joint:
            cells = [z[mask & (group == g)] for g in range(4)]
            if min(map(len, cells)) < 5:
                raise ValueError("Each intersectional training cell needs at least five rows.")
            center = z[mask].mean(axis=0)
            directions.extend(cell.mean(axis=0) - center for cell in cells)
        else:
            left, right = (z[mask & (group == g)] for g in (0, 1))
            if len(left) and len(right):
                d = right.mean(axis=0) - left.mean(axis=0)
                if np.linalg.norm(d) > 1e-10:
                    directions.append(d)

    projection = np.eye(z.shape[1])
    if directions:
        u, s, _ = np.linalg.svd(np.column_stack(directions), full_matrices=False)
        basis = u[:, :np.count_nonzero(s > 1e-8 * s[0])]
        projection -= basis @ basis.T
    return z.mean(axis=0), projection


def project(z, cop):
    center, projection = cop
    return (z - center) @ projection.T + center


def metrics(pred, y, group):
    """Compute group ranges and accuracy as fractions."""
    rates, tprs, fprs, group_acc, cell_acc = [], [], [], [], []
    for g in np.unique(group):
        mask = group == g
        rates.append(pred[mask].mean())
        group_acc.append((pred[mask] == y[mask]).mean())
        for label in (0, 1):
            cell = mask & (y == label)
            if not cell.any():
                raise ValueError("Each group needs both labels for evaluation.")
            (tprs if label else fprs).append(pred[cell].mean())
            cell_acc.append((pred[cell] == label).mean())
    eo, fpr = np.ptp(tprs), np.ptp(fprs)
    return dict(accuracy=(pred == y).mean(), dp=np.ptp(rates), eo=eo,
                aod=(eo + fpr) / 2, worst_group_accuracy=min(group_acc),
                worst_cell_accuracy=min(cell_acc), fpr_gap=fpr)


def correction_targets(oof, group, protected, favorable, joint):
    if not joint:
        return {protected: favorable, 1 - protected: 1 - favorable}
    # In joint mode each group has equal weight in the reference rate.
    pred = oof >= 0.5
    rates = {g: (pred[group == g] == favorable).mean() for g in np.unique(group)}
    reference = np.mean(list(rates.values()))
    return {g: favorable if rate < reference else 1 - favorable
            for g, rate in rates.items() if rate != reference}


def radius(scores, q):
    return float(np.quantile(np.abs(scores - 0.5), q)) if q > 0 else 0.0


def predict(scores, group, width, targets):
    """Use a fixed band and group targets. No task labels are required."""
    pred = (scores >= 0.5).astype(np.int64)
    if width > 0:
        eligible = np.abs(scores - 0.5) <= width
        for g, label in targets.items():
            pred[eligible & (group == g)] = label
    return pred


def calibrate(oof, y, group, protected, favorable, joint=False):
    """Select coverage on pooled out-of-fold predictions only."""
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold scores.")
    targets = correction_targets(oof, group, protected, favorable, joint)
    before = metrics(oof >= 0.5, y, group)
    best = (before["dp"], -before["accuracy"], 0.0)
    for q in np.linspace(0, 0.10, 41)[1:]:
        pred = predict(oof, group, radius(oof, q), targets)
        row = metrics(pred, y, group)
        if (row["accuracy"] >= before["accuracy"] - 0.01 - 1e-12
                and row["eo"] <= before["eo"] + 1e-12
                and row["aod"] <= before["aod"] + 1e-12):
            best = min(best, (row["dp"], -row["accuracy"], float(q)))
    return best[2], targets
