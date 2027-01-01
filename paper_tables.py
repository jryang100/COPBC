from decimal import Decimal

import pandas as pd

from plot_results import METRICS, METHODS, NAMES, STYLES, load_runs, read_table

JOINT = ("adult", "compas", "law", "meps")
LABEL = {key: values[2] for key, values in STYLES.items()}
CONTROLS = {"c-leace": "C-LEACE", "c-leace-bc": "C-LEACE + BC",
            "constrained-lr": "Constrained LR", "group-thresholds": "Group thresholds",
            "group-widths": "Group widths"}
LABEL.update(CONTROLS)
HEADERS = ["Accuracy", "DP", "EO", "AOD", "Worst-group accuracy",
           "Worst-cell accuracy", "FPR gap"]
GROUPS = {
    "adult": ["Women", "Men"],
    "compas": ["Other defendants", "African American defendants"],
    "communities": ["racepctblack ≥ 0.06", "racepctblack < 0.06"],
    "law": ["Non-White students", "White students"],
    "meps": ["Women", "Men"],
    "default_credit": ["Age < 30", "Age ≥ 30"],
}
RACE_SEX = ["Non-White women", "Non-White men", "White women", "White men"]
INTERSECTIONS = {
    "adult": RACE_SEX, "law": RACE_SEX,
    "compas": ["Other men", "Other women", "African-American men", "African-American women"],
    "meps": ["Other women", "Other men", "Non-Hispanic White women", "Non-Hispanic White men"],
}


def mean_sd(x):
    return f"{x.mean():.2f} ± {x.std(ddof=0):.2f}"


def checked(data, keys, columns, groups):
    sizes = data.groupby(keys).run_id.agg(["size", "nunique", "min", "max"])
    if (len(sizes) != groups or not (sizes == [100, 100, 1, 100]).all().all()
            or data[columns].isna().any().any()):
        raise ValueError(f"Incomplete or duplicate runs for {keys}")
    return data


def counts(mode):
    data = read_table("counts")
    cells = data[data["mode"] == mode].set_index(["dataset", "group", "y"])
    return cells[["train", "test"]]


def datasets():
    tasks = {
        "adult": ("Income > 50K", 1, "Sex", "Male"),
        "compas": ("Two-year recidivism", 0, "Race", "Non-African-American"),
        "communities": ("Normalized crime ≤ 0.15", 1, "Normalized racepctblack", "< 0.06"),
        "law": ("Bar passage", 1, "Race", "White"),
        "meps": ("Utilization ≥ 10", 1, "Sex", "Male"),
        "default_credit": ("Default", 0, "Age", "Age ≥ 30"),
    }
    c = counts("single")
    rows = []
    for d, task in tasks.items():
        train, test = c.loc[d].sum()
        cells = [c.loc[(d, g, y)].sum() for g in (0, 1) for y in (0, 1)]
        rows.append([NAMES[d], *task, train + test, train, test, *cells])
    return pd.DataFrame(rows, columns=["Dataset", "Positive class", "b", "Sensitive attribute",
                                       "Privileged group", "Total", "Train", "Test",
                                       "A0 Y0", "A0 Y1", "A1 Y0", "A1 Y1"])


def performance(kind, dataset=None):
    mode = "joint" if kind == "joint-performance" else "single"
    names = JOINT if mode == "joint" else list(NAMES)
    methods = METHODS[mode]
    models = ["lr"]
    columns = ["Dataset"]
    if kind == "controls":
        methods = list(CONTROLS) + ["cop", "bc-only", "cop-bc"]
    elif kind == "forests":
        models, methods = ["rf-encoder", "rf-input"], ["base", "cop-bc"]
        columns.append("Neural encoder")
    if dataset:
        names = [dataset]
    data = load_runs(names)
    rows = []
    for d in names:
        for model in models:
            part = data[(data.dataset == d) & (data.model == model) & (data["mode"] == mode)]
            checked(part[part.method.isin(methods)], ["method"], METRICS, len(methods))
            for m in methods:
                values = part[part.method == m]
                cells = [mean_sd(values[k]) for k in METRICS]
                prefix = [NAMES[d]]
                if kind == "forests":
                    prefix.append("Yes" if model == "rf-encoder" else "No")
                rows.append([*prefix, LABEL[m], *cells])
    return pd.DataFrame(rows, columns=columns + ["Method"] + HEADERS)


def coverage(mode):
    names = list(NAMES) if mode == "single" else JOINT
    data = load_runs(names)
    data = data[(data["mode"] == mode) & (data.model == "lr")]
    rows = []
    for m in METHODS[mode][1:]:
        for gap in ("dp", "eo", "aod"):
            field = "gw_" + gap
            selected = checked(data[data.method == m], ["dataset"], [field], len(names))
            if not selected[field].isin([0, 1]).all():
                raise ValueError("Expected binary Good/Win flags")
            totals = selected.groupby("dataset")[field].sum()
            rows.append([LABEL[m], gap.upper(), *[int(totals[d]) for d in names],
                         f"{100 * selected[field].mean():.2f}"])
    return pd.DataFrame(rows, columns=["Method", "Metric", *[NAMES[d] for d in names], "Overall"])


def rank_panels():
    fixed = ["base", "global1", "random1", "top1", "global_random2", "random2", "cop"]
    adaptive = ["energy95", "noise95"]
    data = checked(read_table("ranks"), ["dataset", "method"], ["rank", "accuracy", "aod"], 54)
    a, b = [], []
    for d in NAMES:
        group = data[data.dataset == d].groupby("method")
        for metric in ("accuracy", "aod"):
            a.append([NAMES[d], metric.upper() if metric == "aod" else "Accuracy",
                      *[mean_sd(group.get_group(m)[metric]) for m in fixed]])
        row = [NAMES[d]]
        for m in adaptive:
            x = group.get_group(m)
            row.extend([f"{x['rank'].mean():.2f}", mean_sd(x.accuracy), mean_sd(x.aod)])
        b.append(row)
    return {"fixed-rank": pd.DataFrame(a, columns=["Dataset", "Metric", "Base", "Global", "Random (1)",
                                            "COP Top-1", "Global + random", "Random (2)", "Full-rank COP"]),
            "adaptive-rank": pd.DataFrame(b, columns=["Dataset"] + [f"{rule} / {metric}"
                                for rule in ("95% energy", "Bootstrap")
                                for metric in ("Mean rank", "Accuracy", "AOD")])}


def cell_counts():
    rows = []
    for mode, labels in [("single", GROUPS), ("joint", INTERSECTIONS)]:
        cells = counts(mode)
        for d, names in labels.items():
            for g, label in enumerate(names):
                sizes = [cells.loc[(d, g, y), part] for part in ("train", "test") for y in (0, 1)]
                rows.append([NAMES[d], mode, label, *sizes])
    return pd.DataFrame(rows, columns=["Dataset", "Mode", "Group", "Train Y0", "Train Y1",
                                       "Test Y0", "Test Y1"])


def group_sensitivity():
    """Compare BC weighting schemes using the paired intersectional DP gaps."""
    data = load_runs(JOINT)
    selected = data[(data["mode"] == "joint") & (data.model == "lr") &
                    (data.method == "cop-bc")]
    weighted = checked(read_table("weighted_dp"), ["dataset"], ["weighted_dp"], len(JOINT))
    paired = selected.merge(weighted, on=["dataset", "run_id"], validate="one_to_one")
    checked(paired, ["dataset"], ["dp", "weighted_dp"], len(JOINT))
    rows = []
    for d in JOINT:
        part = paired[paired.dataset == d]
        rows.append([NAMES[d], mean_sd(part.dp), mean_sd(part.weighted_dp)])
    return pd.DataFrame(rows, columns=["Dataset", "DP equal", "DP group-size weighted"])


def overlap():
    proj = checked(read_table("projection"), ["dataset"], ["overlap_pct"], 6)
    data = load_runs(NAMES)
    lr = data[(data["mode"] == "single") & (data.model == "lr")]
    rows = []
    for d in NAMES:
        row = [NAMES[d], f"{proj.loc[proj.dataset == d, 'overlap_pct'].mean():.2f}"]
        for k in ("accuracy", "worst_group_accuracy"):
            v = lr[lr.dataset == d].pivot(index="run_id", columns="method", values=k)
            for a, b in [("cop", "base"), ("cop-bc", "cop"), ("cop-bc", "base")]:
                row.append(f"{(v[a] - v[b]).mean():.2f}")
        rows.append(row)
    return pd.DataFrame(rows, columns=["Dataset", "Overlap (%)"] +
                        [f"{k} / {p}" for k in ("Overall", "Worst-group")
                         for p in ("COP vs Base", "COP-BC vs COP", "COP-BC vs Base")])


def distances():
    keys = ["base", "leace", "c-leace", "cop"]
    data = checked(read_table("distances"), ["dataset"], keys, 6)
    rows = []
    for d in NAMES:
        v = data.loc[data.dataset == d, keys].mean()
        rows.append([NAMES[d], *[f"{x:.3f}" for x in v], f"{100 * (1 - v.cop / v.base):.2f}"])
    return pd.DataFrame(rows, columns=["Dataset", "Base", "LEACE", "C-LEACE", "COP", "Reduction (%)"])


def calibration(kind):
    strategies = ("OOF calibration", "Test (OOF radius)", "Test (recomputed radius)")
    fields = ["selected", "eligible", "changed", "dp_reduction", "accuracy_loss",
              "eo_increase", "aod_increase"]
    data = checked(read_table("radius_transfer"), ["setting", "evaluation", "dataset"], fields, 30)
    # The accuracy budget is 1 pp. EO and AOD have zero tolerance relative to COP.
    excess = data[["accuracy_loss", "eo_increase", "aod_increase"]] - [1, 0, 0]
    excess = excess.where(excess > 1e-10)
    data["maximum"] = excess.max(axis=1).fillna(0)
    rows = []
    for mode, label, names in [("single", "Single", NAMES), ("joint", "Intersectional", JOINT)]:
        subset = data[data.setting == mode]
        if kind == "radius-transfer":
            for ev in strategies:
                part = subset[subset.evaluation == ev]
                if len(part) != 100 * len(names):
                    raise ValueError(f"Incomplete calibration data for {mode}, {ev}")
                rows.append([label, ev, f"{(part.eligible - part.selected).abs().mean():.2f}",
                             f"{part.dp_reduction.mean():.2f}", f"{part.accuracy_loss.mean():.2f}",
                             f"{100 * (part.maximum > 0).mean():.2f}", f"{part.maximum.mean():.3f}"])
        else:
            for d in names:
                part = subset[(subset.evaluation == strategies[-1]) & (subset.dataset == d)]
                # Coverage is a discrete grid. Round decimal ties to even.
                mu = sum(Decimal(str(v)) for v in part.selected.round(2)) / len(part)
                violations = excess.loc[part.index]
                rows.append([label, NAMES[d], f"{mu:.2f} ± {part.selected.std(ddof=0):.2f}",
                             mean_sd(part.eligible), mean_sd(part.changed), *violations.count(),
                             (part.maximum > 0).sum(),
                             *["–" if pd.isna(v) else f"{v:.2f}" for v in violations.mean()]])
    if kind == "radius-transfer":
        headers = ["Setting", "Evaluation", "Coverage MAE", "DP gap reduction", "Accuracy loss",
                   "Any violation (%)", "Mean maximum excess"]
    else:
        headers = ["Setting", "Dataset", "Selected", "Eligible", "Changed", "Acc. (%)", "EO (%)",
                   "AOD (%)", "Any (%)", "Acc. excess", "EO excess", "AOD excess"]
    return pd.DataFrame(rows, columns=headers)


def budget_sensitivity(dataset=None):
    """Single-attribute BC changes relative to COP, in percentage points."""
    names = [dataset] if dataset else list(NAMES)
    data = read_table("calibration")
    fields = ["d_accuracy", "oof_d_accuracy", "d_dp", "d_eo", "d_aod"]
    data = checked(data[data.dataset.isin(names)], ["dataset", "budget_pp", "cap_pct"],
                   fields, len(names) * 6)
    rows = []
    for (budget, cap), part in data.groupby(["budget_pp", "cap_pct"]):
        if set(part.dataset) != set(names):
            raise ValueError(f"Missing dataset at budget {budget} and cap {cap}")
        loss = -part.d_accuracy
        excess = pd.DataFrame({"accuracy": loss - budget, "eo": part.d_eo, "aod": part.d_aod})
        violations = excess > 1e-10
        rows.append([budget, cap, len(part), (part.d_dp < -1e-9).sum(),
                     (part.d_eo > 1e-9).sum(), (part.d_aod > 1e-9).sum(),
                     -part.d_dp.mean(), -part.oof_d_accuracy.mean(), loss.mean(),
                     loss.median(), loss.quantile(.95), 100 * violations.accuracy.mean(),
                     100 * (loss > 1 + 1e-10).mean(), *excess.where(violations).mean()])
    columns = ["budget_pp", "cap_pct", "runs", "lower_DP", "higher_EO", "higher_AOD",
               "DP_reduction_pp", "OOF_loss_pp", "test_loss_pp", "median_loss_pp",
               "p95_loss_pp", "above_budget_pct", "above_1pp_pct", "accuracy_excess_pp",
               "EO_excess_pp", "AOD_excess_pp"]
    table = pd.DataFrame(rows, columns=columns)
    for field in columns[6:]:
        digits = 3 if field == "median_loss_pp" else 2
        table[field] = table[field].map(lambda x: "–" if pd.isna(x) else f"{x:.{digits}f}")
    return table


PERFORMANCE = ("performance", "joint-performance", "controls", "forests")
BUILDERS = {
    "datasets": datasets,
    "coverage": lambda: coverage("single"),
    "joint-coverage": lambda: coverage("joint"),
    "cell-counts": cell_counts,
    "group-sensitivity": group_sensitivity,
    "overlap": overlap,
    "distances": distances,
    "violations": lambda: calibration("violations"),
    "radius-transfer": lambda: calibration("radius-transfer"),
}
FILTERABLE = (*PERFORMANCE, "sensitivity")
TABLES = (*FILTERABLE, *BUILDERS, "ranks")


def tables(kind, dataset=None):
    if kind == "performance":
        for d in ([dataset] if dataset else NAMES):
            yield f"performance-{d}", performance(kind, d)
    elif kind in PERFORMANCE:
        yield kind + (f"-{dataset}" if dataset else ""), performance(kind, dataset)
    elif kind == "sensitivity":
        yield kind + (f"-{dataset}" if dataset else ""), budget_sensitivity(dataset)
    elif kind == "ranks":
        yield from rank_panels().items()
    else:
        yield kind, BUILDERS[kind]()


def export(kind, directory, dataset=None):
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    for key in (TABLES if kind == "all" else [kind]):
        for name, frame in tables(key, dataset):
            if directory:
                path = directory / f"{name}.csv"
                frame.to_csv(path, index=False, encoding="utf-8-sig")
                print(path)
            else:
                print(f"\n{name}")
                print(frame.to_string(index=False))
