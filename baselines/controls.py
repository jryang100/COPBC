"""Controls for the COP projection and the boundary rule."""
import numpy as np
from scipy.special import expit

from copbc import metrics


def constrained_lr(z, y, test, projection):
    """Solve the original-space equality-constrained logistic problem by Newton steps."""
    # The kernel of the COP projector is the forbidden coefficient subspace.
    values, vectors = np.linalg.eigh(projection)
    basis = vectors[:, values < 0.5]
    x = np.column_stack((z, np.ones(len(y))))
    a = np.vstack((basis, np.zeros((1, basis.shape[1]))))
    reg = np.eye(x.shape[1])
    reg[-1, -1] = 0.0
    w = np.zeros(x.shape[1])
    w[-1] = np.log(y.mean() / (1 - y.mean()))

    def objective(v):
        return np.logaddexp(0, (1.0 - 2*y) * (x @ v)).sum() + 0.5 * (v[:-1] @ v[:-1])

    for _ in range(60):
        p = expit(x @ w)
        grad = x.T @ (p - y) + reg @ w
        err = np.linalg.norm(grad - a @ (a.T @ grad), np.inf) / len(y)
        if err < 1e-10:
            break
        h = x.T @ ((p * (1-p))[:, None] * x) + reg
        block = np.block([[h, a], [a.T, np.zeros((a.shape[1], a.shape[1]))]])
        step = np.linalg.solve(block, -np.r_[grad, a.T @ w])[:len(w)]
        rate, old = 1.0, objective(w)
        while (objective(w + rate*step) > old + 1e-4 * rate * (grad @ step) + 1e-10
               and rate > 1e-8):
            rate *= 0.5
        w += rate * step
    if err >= 1e-7 or np.any(np.abs(a.T @ w) >= 1e-9) or not np.isfinite(w).all():
        raise RuntimeError("Constrained LR failed to converge.")
    return expit(test @ w[:-1] + w[-1]) >= 0.5


def feasible_pairs(counts, reference, n):
    left, right = counts
    dp, eo, fp = [abs(left[k][:, None] - right[k]) for k in range(3)]
    acc = (left[3][:, None] + right[3]) / n
    ok = ((acc >= reference['accuracy'] - 0.01 - 1e-12)
          & (eo <= reference['eo'] + 1e-12)
          & (0.5 * (eo + fp) <= reference['aod'] + 1e-12))
    i, j = np.nonzero(ok)
    return i, j, dp[i, j], acc[i, j]


def group_thresholds(oof, y, group, test, test_group):
    """Independent thresholds on COP scores, optimized using OOF labels only."""
    # The final sentinel includes the all-negative rule even for scores equal to 1.
    grid = np.r_[np.arange(401) / 400.0, np.nextafter(1.0, 2.0)]
    counts = []
    for g in (0, 1):
        mask = group == g
        pos = np.sort(oof[mask & (y == 1)])
        neg = np.sort(oof[mask & (y == 0)])
        tp = len(pos) - np.searchsorted(pos, grid)
        fp = len(neg) - np.searchsorted(neg, grid)
        counts.append(((tp + fp) / mask.sum(), tp / len(pos),
                       fp / len(neg), tp + len(neg) - fp))
    ref = metrics(oof >= 0.5, y, group)
    i, j, dp, acc = feasible_pairs(counts, ref, len(y))
    best = dp <= dp.min() + 1e-12
    best &= acc >= acc[best].max() - 1e-12
    i, j = i[best], j[best]
    k = np.argmin(abs(i - 200) + abs(j - 200))
    thresholds = grid[[i[k], j[k]]]
    return test >= thresholds[test_group]


def group_widths(oof, y, group, train, test, test_group, protected, favorable):
    """Separate coverages, each mapped to the pooled margin distribution."""
    grid = np.linspace(0, 0.1, 41)
    radii = np.quantile(abs(oof - 0.5), grid)
    radii[0] = 0
    counts = []
    for g in (0, 1):
        mask = group == g
        margins = abs(oof[mask] - 0.5)
        target = favorable if g == protected else 1 - favorable
        eligible = (radii[:, None] > 0) & (margins <= radii[:, None])
        pred = np.where(eligible, target, oof[mask] >= 0.5)
        counts.append((pred.mean(1), pred[:, y[mask] == 1].mean(1),
                       pred[:, y[mask] == 0].mean(1), (pred == y[mask]).sum(1)))
    ref = metrics(oof >= 0.5, y, group)
    i, j, dp, acc = feasible_pairs(counts, ref, len(y))
    k = np.lexsort((j, i, abs(i-j), i+j, -acc, dp))[0]
    deployed = np.quantile(abs(train - 0.5), grid)
    deployed[0] = 0
    width = deployed[[i[k], j[k]]][test_group]
    target = np.where(test_group == protected, favorable, 1 - favorable)
    return np.where((width > 0) & (abs(test-0.5) <= width), target, test >= 0.5)
