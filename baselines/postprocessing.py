"""Binary COV (Vromman et al.) and GSTAR adapted from Taeuk-Jang/GSTAR."""
from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split


def cov_predict(p, group):
    """Repair a test batch without labels, using gamma=0.5 and epsilon=0.

    The KKT solution clips a soft-threshold shift. Bisection finds the
    multiplier giving zero covariance with binary group membership.
    """
    c = group - group.mean()
    gamma = beta = 0.5

    def candidate(multiplier):
        v = multiplier * c
        delta = np.zeros_like(p)
        high = v > gamma
        low = v < -gamma
        delta[high] = -(v[high] - gamma) / (2.0 * beta)
        delta[low] = -(v[low] + gamma) / (2.0 * beta)
        return np.clip(p + delta, 0.0, 1.0)

    lo, hi = -1.0, 1.0
    while float(c @ candidate(lo)) < 0:
        lo *= 2.0
    while float(c @ candidate(hi)) > 0:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if float(c @ candidate(mid)) > 0.0:
            lo = mid
        else:
            hi = mid
    return candidate(0.5 * (lo + hi)) >= 0.5


@dataclass
class ParametricDistribution:
    name: str
    parameters: tuple

    def cdf(self, x):
        return getattr(stats, self.name).cdf(x, *self.parameters)

    def pdf(self, x):
        return getattr(stats, self.name).pdf(x, *self.parameters)


def _fit_distribution(values):
    """Official GSTAR candidate family and maximum mean log-likelihood rule."""
    d = np.sort(np.asarray(values, dtype=float))
    if len(d) < 5:
        raise ValueError("too few values to fit GSTAR distribution")
    trimmed = d[:max(4, int(len(d) * 0.995))] - 1e-4
    candidates = []
    try:
        par = stats.t.fit(trimmed)
        candidates.append((np.mean(stats.t.logpdf(d, *par)), "t", par))
    except Exception:
        pass
    try:
        par = stats.gamma.fit(d, floc=float(d.min() - 1e-3))
        candidates.append((np.mean(stats.gamma.logpdf(d, *par)), "gamma", par))
    except Exception:
        pass
    try:
        par = stats.norm.fit(trimmed)
        candidates.append((np.mean(stats.norm.logpdf(d, *par)), "norm", par))
    except Exception:
        pass
    candidates = [c for c in candidates if np.isfinite(c[0])]
    if not candidates:
        sd = max(float(np.std(d)), 1e-6)
        return ParametricDistribution("norm", (float(np.mean(d)), sd))
    _, name, parameters = max(candidates, key=lambda item: item[0])
    return ParametricDistribution(name, tuple(float(x) for x in parameters))


def _gstar_config(logit, y, a):
    y, a = np.asarray(y), np.asarray(a)
    counts = {
        "n00": int(np.sum((a == 0) & (y == 0))),
        "n10": int(np.sum((a == 0) & (y == 1))),
        "n01": int(np.sum((a == 1) & (y == 0))),
        "n11": int(np.sum((a == 1) & (y == 1))),
    }
    if min(counts.values()) < 5:
        raise ValueError(f"too few samples in GSTAR cell: {counts}")
    dists = {}
    for label in (0, 1):
        for group in (0, 1):
            dists[f"{label}{group}"] = _fit_distribution(
                np.asarray(logit)[(y == label) & (a == group)])
    n00, n10, n01, n11 = (counts[k] for k in ("n00", "n10", "n01", "n11"))
    n = n00 + n10 + n01 + n11
    eop = n * np.array([1/n11, 0, 0, 0, -1/n10, 0, 0, 0.0])[:, None]
    pe = n * np.array([0, 0, 1/n01, 0, 0, 0, -1/n00, 0.0])[:, None]
    dp = n * np.array([1/(n11+n01), 0, 1/(n11+n01), 0,
                       -1/(n10+n00), 0, -1/(n10+n00), 0.0])[:, None]
    matrices = {"DP": dp, "EOdds": np.concatenate([eop, pe], axis=1),
                "DP+EOdds": np.concatenate([dp, eop, pe], axis=1)}
    return counts, dists, matrices


def _confusion(theta, counts, dists):
    t1, t0 = float(theta[0]), float(theta[1])
    n = sum(counts.values())
    return np.array([
        counts["n11"] * (1-dists["11"].cdf(t1)), counts["n11"] * dists["11"].cdf(t1),
        counts["n01"] * (1-dists["01"].cdf(t1)), counts["n01"] * dists["01"].cdf(t1),
        counts["n10"] * (1-dists["10"].cdf(t0)), counts["n10"] * dists["10"].cdf(t0),
        counts["n00"] * (1-dists["00"].cdf(t0)), counts["n00"] * dists["00"].cdf(t0),
    ], dtype=float)[:, None] / n


def _confusion_derivative(theta, counts, dists):
    t1, t0 = float(theta[0]), float(theta[1])
    n = sum(counts.values())
    return np.array([
        [-counts["n11"]*dists["11"].pdf(t1), counts["n11"]*dists["11"].pdf(t1),
         -counts["n01"]*dists["01"].pdf(t1), counts["n01"]*dists["01"].pdf(t1), 0, 0, 0, 0],
        [0, 0, 0, 0, -counts["n10"]*dists["10"].pdf(t0), counts["n10"]*dists["10"].pdf(t0),
         -counts["n00"]*dists["00"].pdf(t0), counts["n00"]*dists["00"].pdf(t0)],
    ], dtype=float) / n


def _gstar_loss(theta, config, matrix, penalty):
    counts, dists = config
    z = _confusion(theta, counts, dists)
    c = np.array([0, 1, 1, 0, 0, 1, 1, 0.0])[:, None]
    return float((c.T @ z) ** 2 + penalty * np.linalg.norm(matrix.T @ z) ** 2)


def _coordinate_delta(theta, index, config, matrix, penalty):
    counts, dists = config
    z = _confusion(theta, counts, dists)
    dzdt = _confusion_derivative(theta, counts, dists)
    c = np.array([0, 1, 1, 0, 0, 1, 1, 0.0])[:, None]
    m = float(c.T @ z)
    l = (matrix.T @ z).reshape(-1)
    a = float((c.T @ dzdt.T)[:, index])
    b = (matrix.T @ dzdt.T)[:, index].reshape(-1)
    denominator = a*a + penalty * float(np.sum(b*b))
    if not np.isfinite(denominator) or denominator <= 1e-20:
        return 0.0
    delta = -(a*m + penalty*float(np.sum(b*l))) / denominator
    return float(delta) if np.isfinite(delta) else 0.0


def gstar_fit(cal_logit, cal_y, cal_a, val_logit, val_y, val_a,
              constraint="DP+EOdds", penalty=100.0, iterations=50):
    """Official GSTAR alternating update, with validation-best checkpoint."""
    cal_counts, cal_dists, cal_matrices = _gstar_config(cal_logit, cal_y, cal_a)
    val_counts, val_dists, val_matrices = _gstar_config(val_logit, val_y, val_a)
    cal_config = (cal_counts, cal_dists)
    val_config = (val_counts, val_dists)
    matrix, val_matrix = cal_matrices[constraint], val_matrices[constraint]
    theta = np.zeros(2, dtype=float)
    best_theta, best_loss = theta.copy(), _gstar_loss(theta, val_config, val_matrix, penalty)
    for _ in range(iterations):
        for index in (0, 1):
            theta[index] += _coordinate_delta(theta, index, cal_config, matrix, penalty)
            val_loss = _gstar_loss(theta, val_config, val_matrix, penalty)
            if np.isfinite(val_loss) and val_loss < best_loss:
                best_loss, best_theta = val_loss, theta.copy()
    return best_theta


def gstar_predict(train, y, group, test, test_group):
    """Select thresholds using a stratified split of the training logits."""
    def logit(p):
        p = np.clip(p, 1e-8, 1 - 1e-8)
        return np.log(p / (1 - p))

    cal, val = train_test_split(np.arange(len(y)), test_size=0.2,
                                random_state=42, stratify=2*y + group)
    scores = logit(train)
    theta = gstar_fit(scores[cal], y[cal], group[cal],
                      scores[val], y[val], group[val], constraint="DP+EOdds")
    # GSTAR stores the threshold for group 1 first.
    return logit(test) > np.where(test_group == 1, theta[0], theta[1])
