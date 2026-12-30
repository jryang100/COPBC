"""Fair-SMOTE on encoded inputs for binary and intersectional groups."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression



def oversample(x, y, group, seed, f=0.8, cr=0.8):
    """Apply Fair-SMOTE differential-evolution sampling to every (Y,G) cell."""
    rng = np.random.default_rng(seed)
    groups = np.unique(group)
    sizes = {
        (label, int(g)): int(np.sum((y == label) & (group == g)))
        for label in (0, 1) for g in groups
    }
    if any(value < 3 for value in sizes.values()):
        raise ValueError("Fair-SMOTE requires at least three rows per cell")
    target = max(sizes.values())
    boolean = np.all((x == 0) | (x == 1), axis=0)
    additions, labels, added_groups = [], [], []
    for label in (0, 1):
        for g in groups:
            cell = x[(y == label) & (group == g)]
            required = target - len(cell)
            if required <= 0:
                continue
            parent_idx = rng.integers(len(cell), size=required)
            parents = cell[parent_idx]
            ids, inverse = np.unique(parent_idx, return_inverse=True)
            near = cKDTree(cell).query(cell[ids], k=3, workers=1)[1][inverse]
            neighbour_1, neighbour_2 = cell[near[:, 1]], cell[near[:, 2]]
            switch = rng.random(parents.shape) < cr
            synthetic = np.where(
                switch, parents + f * (neighbour_1 - neighbour_2), parents
            )
            if np.any(boolean):
                picks = rng.integers(3, size=(required, int(boolean.sum())))
                choices = np.stack(
                    (parents[:, boolean], neighbour_1[:, boolean], neighbour_2[:, boolean]),
                    axis=-1,
                )
                chosen = np.take_along_axis(choices, picks[..., None], axis=-1)[..., 0]
                synthetic[:, boolean] = np.where(
                    switch[:, boolean], chosen, parents[:, boolean]
                )
            additions.append(synthetic.astype(np.float32))
            labels.append(np.full(required, label, dtype=np.int64))
            added_groups.append(np.full(required, g, dtype=np.int64))
    if additions:
        x = np.concatenate((x, *additions))
        y = np.concatenate((y, *labels))
        group = np.concatenate((group, *added_groups))
    return x, y, group


def joint_filter(x, y, group, seed):
    """Retain samples whose label prediction is invariant to all four groups."""
    race, sex = group // 2, group % 2
    design = np.column_stack((x, race, sex))
    detector = LogisticRegression(
        C=1.0, max_iter=1000, random_state=seed
    ).fit(design, y)
    reference = detector.predict(design)
    stable = np.ones(len(y), dtype=bool)
    for alternative in range(4):
        counterfactual = np.column_stack((
            x,
            np.full(len(y), alternative // 2),
            np.full(len(y), alternative % 2),
        ))
        stable &= detector.predict(counterfactual) == reference
    if np.unique(y[stable]).size < 2:
        raise ValueError("situation filtering removed one task class")
    return x[stable], y[stable]


def situation_filter(x, y, a, seed):
    x_with_a = np.column_stack((x, a))
    detector = LogisticRegression(C=1.0, max_iter=1000,
                                  random_state=seed).fit(x_with_a, y)
    flipped = np.column_stack((x, 1 - a))
    keep = detector.predict(x_with_a) == detector.predict(flipped)
    if np.unique(y[keep]).size < 2:
        raise ValueError("situation filter removed a class")
    return x[keep], y[keep]
