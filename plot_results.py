import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"
NAMES = {
    "adult": "Adult", "compas": "COMPAS", "communities": "Communities",
    "law": "Law School", "meps": "MEPS", "default_credit": "Default Credit",
}
METRICS = ["accuracy", "dp", "eo", "aod", "worst_group_accuracy",
           "worst_cell_accuracy", "fpr_gap"]
STYLES = {
    "base": ("#203855", "h", "Base"),
    "fair-smote": ("#88553b", "X", "Fair-SMOTE"),
    "rnf": ("#565c65", "<", "RNF"),
    "leace": ("#ffda18", "P", "LEACE"),
    "cfair": ("#258bae", ">", "CFair"),
    "cov": ("#144cb4", "^", "COV"),
    "gstar": ("#e76d00", "s", "GSTAR"),
    "cop": ("#008f83", "D", "COP"),
    "bc-only": ("#8034b4", "v", "BC-only"),
    "cop-bc": ("#e30000", "o", "COP-BC"),
    "leace-joint": ("#ffda18", "P", "LEACE-Joint"),
}
METHODS = {
    "single": [m for m in STYLES if m != "leace-joint"],
    "joint": ["base", "fair-smote", "leace-joint", "cop-bc"],
}


def read_table(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip")


def load_runs(datasets):
    frames = []
    for name in datasets:
        df = read_table(name).assign(dataset=name)
        for key, part in df.groupby(["mode", "model", "method"]):
            if sorted(part.run_id) != list(range(1, 101)):
                raise ValueError(f"Expected 100 paired runs for {name} {key}")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summary(runs):
    for (d, mode, model), frame in runs.groupby(["dataset", "mode", "model"], sort=False):
        print(f"\n{NAMES[d]} / {mode} / {model} (mean ± SD)")
        rows = {}
        for method, part in frame.groupby("method"):
            rows[method] = [f"{part[k].mean():.2f} ± {part[k].std(ddof=0):.2f}"
                            for k in METRICS]
        print(pd.DataFrame.from_dict(rows, orient="index", columns=METRICS).to_string())
    for mode, frame in runs.groupby("mode"):
        flags = ["gw_dp", "gw_eo", "gw_aod"]
        coverage = frame.dropna(subset=flags).groupby("method")[flags].mean() * 100
        print(f"\n{mode} Fairea Good/Win coverage (%) across selected datasets")
        print(coverage.to_string(float_format=lambda x: f"{x:.2f}"))


def motivation(runs):
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    def panel():
        fig, ax = plt.subplots(figsize=(4, 3.53))
        fig.subplots_adjust(left=.167, right=.99, bottom=.185, top=.975)
        ax.grid(axis="y", color="#e4e7e9", lw=.55)
        return fig, ax

    data = read_table("projection")
    tasks = {
        "adult": ("Income ≤ 50K", "Income > 50K", "income labels"),
        "communities": ("Crime > 0.15", "Crime ≤ 0.15", "crime labels"),
    }
    for d, labels in tasks.items():
        fig, ax = panel()
        means = data[data.dataset == d][["global_vs_0", "global_vs_1", "0_vs_1"]].mean()
        ax.bar(range(3), means, width=.63, color=["#666", "#999", "#d3d3d3"])
        ax.set_xticks(range(3), ["Global vs.\n" + labels[0], "Global vs.\n" + labels[1],
                                 "Between\n" + labels[2]], fontsize=10.5)
        ax.axhline(1, lw=.8, color="#999", ls="--")
        ax.set(ylim=(0, 1.112), ylabel="Absolute cosine similarity")
        for i, value in enumerate(means):
            ax.text(i, value + .025, f"{value:.3f}", ha="center", va="bottom",
                    bbox=dict(fc="white", ec="none", pad=.3))
        yield fig, f"motivation_{d}_direction_similarity"

    fig, ax = panel()
    ax.grid(axis="x", color="#e4e7e9", lw=.5)
    styles = [("s", "none"), ("X", "--"), ("o", "-")]
    main = runs[(runs["mode"] == "single") & (runs.model == "lr")]
    for d, color in [("adult", "#416fb0"), ("communities", "#368632")]:
        means = main[main.dataset == d].groupby("method")[["accuracy", "aod"]].mean()
        glob = data[data.dataset == d][["global_accuracy", "global_aod"]].mean()
        points = np.array([means.loc["base"], glob, means.loc["cop"]])
        for i, (marker, line) in enumerate(styles):
            if i:
                ax.plot(*points[[0, i]].T, ls=line, color=color, lw=1.4)
            ax.plot(*points[i], marker=marker, color=color, ms=6,
                    mfc=color if i else "white")
        ax.annotate(NAMES[d], points[0], xytext=(-9, 0 if d == "communities" else -3),
                    textcoords="offset points", ha="right", va="center", color=color,
                    fontsize=10.5, weight="bold", bbox=dict(fc="white", alpha=.86, pad=.3, ec="none"))
    ax.set(xlim=(65, 89), ylim=(0, 23), xlabel="Accuracy (%)", ylabel="AOD gap (pp)")
    handles = [Line2D([], [], marker=m, ls=line, color="#555", ms=5,
                      mfc="white" if i == 0 else "#555") for i, (m, line) in enumerate(styles)]
    ax.legend(handles, ["Base", "Global mean projection", "Conditional projection"],
              loc="lower left", frameon=False, borderpad=0, handletextpad=.45,
              handlelength=1.4, fontsize=9.4, labelspacing=.35)
    yield fig, "motivation_projection_outcomes"


def frontier(points):
    """Minimize gap and maximize accuracy across all plotted methods."""
    points = np.unique(points.round(11), axis=0)
    ordered = points[np.lexsort((-points[:, 1], points[:, 0]))]
    best = np.maximum.accumulate(ordered[:, 1])
    return ordered[np.r_[True, ordered[1:, 1] > best[:-1]]]


def tradeoff(runs, mode):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    single = mode == "single"
    methods = METHODS[mode]
    selected = runs[(runs["mode"] == mode) & (runs.model == "lr") &
                    runs.method.isin(methods)]
    datasets = [d for d in NAMES if d in selected.dataset.values]
    if not datasets:
        raise ValueError("No joint results for this dataset.")
    n = len(datasets)
    height = 1.08 * n + (.8 if single else .81)
    if n == 1:
        height = 2.6
    fig, axes = plt.subplots(n, 3, figsize=(7.24, height), squeeze=False, sharey="row")
    fig.subplots_adjust(left=.187, right=.985, top=1 - (.70 if single else .56) / height,
                        bottom=.29 / height, wspace=.137, hspace=.39 if single else .355)
    for row, dataset in enumerate(datasets):
        frame = selected[selected.dataset == dataset]
        if len(frame) != 100 * len(methods):
            raise ValueError(f"Incomplete {mode} result table for {dataset}")
        for col, metric in enumerate(["dp", "eo", "aod"]):
            ax = axes[row, col]
            ax.grid(color="#dae1e7", lw=.4)
            for method in methods:
                color, marker, _ = STYLES[method]
                part = frame[frame.method == method]
                style = dict(s=5.6 if single else 9.4, linewidths=0, alpha=.58 if single else .7)
                if method in ("leace", "leace-joint"):
                    style.update(s=10.8 if single else 16, linewidths=.28, edgecolors="#775900",
                                 alpha=.83, zorder=2.3)
                if method == "cop-bc":
                    style.update(s=7.3 if single else 10, linewidths=.23, edgecolors="white",
                                 alpha=.83, zorder=4)
                ax.scatter(part[metric], part.accuracy, marker=marker, color=color, **style)
            best = frontier(frame[[metric, "accuracy"]].to_numpy())
            ax.plot(*best.T, color="#1d2935", lw=.94, ls=(0, (3, 2)), zorder=5)
            ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2, integer=True))
            ax.tick_params(labelsize=8.3, pad=1.7)
            if row == 0:
                ax.set_title("Δ" + metric.upper() + " (pp)", fontsize=9.5, pad=5, weight="bold")
            if col == 0:
                rect = ax.get_position()
                fig.text(.154, (rect.y0 + rect.y1) / 2, NAMES[dataset].replace(" ", "\n"),
                         ha="right", va="center", weight="bold", fontsize=8.4)
            ax.margins(x=.058, y=.10)
    order = np.array(methods).reshape(2, 5).T.ravel() if single else methods
    handles = []
    for method in order:
        color, marker, label = STYLES[method]
        yellow = method in ("leace", "leace-joint")
        handles.append(Line2D([], [], ls="none", marker=marker, mfc=color, label=label,
                              mec="#775900" if yellow else color, ms=6.1 if yellow else 5,
                              mew=.55 if yellow else .92))
    fig.legend(handles=handles, ncol=5 if single else 4, frameon=False, loc="upper center",
               fontsize=8.9 if single else 9.4, handlelength=1, handletextpad=.34,
               columnspacing=1.48, bbox_to_anchor=(.5, .999), labelspacing=.47)
    fig.text(.013, .46, "Accuracy (%)", rotation=90, va="center", ha="center", fontsize=9.6)
    suffix = "_" + datasets[0] if n == 1 else ""
    yield fig, mode + "_accuracy_pareto" + suffix


def stability():
    import matplotlib.pyplot as plt

    data = read_table("projection")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.subplots_adjust(left=.165, right=.925, top=.79, bottom=.09, wspace=.37)
    panels = [
        ("(a)  Subspace stability (%)", 50, [
            ("median_pct", "Median", "#00645e", "o", -.20),
            ("p05_pct", "5th percentile", "#27589a", "D", .20)]),
        ("(b)  Class-mean overlap (%)", 0, [
            ("overlap_pct", "Squared class separation removed", "#86324e", "o", 0)]),
    ]
    for ax, (title, lower, series) in zip(axes, panels):
        rng = np.random.default_rng(1219)  # Display jitter only
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=39)
        ax.set(xlim=(lower, 100), ylim=(5.5, -.5), xticks=np.linspace(lower, 100, 6))
        ax.set_yticks(range(6), list(NAMES.values()))
        ax.tick_params(axis="y", length=0, pad=9)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", lw=.6, color="#d9e0e5")
        ax.text(1.20, 1.04, "Mean", ha="right", transform=ax.transAxes, weight="bold", fontsize=10)
        for i, d in enumerate(NAMES):
            if i:
                ax.axhline(i - .5, lw=.55, color="#e8edf0")
            for field, label, color, marker, offset in series:
                values = data.loc[data.dataset == d, field]
                y = i + offset
                ax.scatter(values, y + rng.uniform(-.12, .12, len(values)),
                           s=7, color=color, alpha=.25, lw=0)
                ax.plot(values.mean(), y, marker=marker, color=color, mec="white", ms=8,
                        label=label if i == 0 else None)
                ax.text(1.20, y, f"{values.mean():.2f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", color=color, fontsize=10, weight="bold")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.025), fontsize=10, frameon=False,
                  ncol=len(series), handlelength=1, handletextpad=.4, borderaxespad=0)
    yield fig, "cop_stability_cos2"


def sensitivity():
    import matplotlib.pyplot as plt

    table = read_table("calibration")
    panels = [
        (table[table.cap_pct == 10], "budget_pp", "Permitted OOF accuracy loss (pp)",
         "accuracy_budget"),
        (table[table.budget_pp == 1], "cap_pct",
         r"Maximum candidate boundary coverage $q_{\max}$ (%)", "correction_cap"),
    ]
    for data, key, xlabel, name in panels:
        fig, ax = plt.subplots(figsize=(5.1, 3.88))
        fig.subplots_adjust(left=.154, right=.975, top=.97, bottom=.18)
        groups = data.groupby(key)
        if not groups.size().eq(600).all():
            raise ValueError("Expected 600 runs per BC setting")
        for field, sign, color, marker, label in [
            ("d_dp", -1, "#0078bb", "o", "Lower test DP"),
            ("d_eo", 1, "#da6000", "s", "Higher test EO"),
            ("d_aod", 1, "#16a460", "^", "Higher test AOD"),
        ]:
            counts = groups[field].apply(lambda x: (sign * x > 1e-9).sum())
            ax.plot(counts.index, counts, marker=marker, c=color, lw=1.8, label=label, ms=6.5)
        ax.grid(color="#d9dfe4", lw=.6)
        ax.set_xticks(sorted(data[key].unique()))
        ax.set(ylim=(-15, 610), ylabel="Number of runs meeting each condition", xlabel=xlabel)
        ax.legend(loc="center right", bbox_to_anchor=(1, .47), fontsize=10, framealpha=1)
        yield fig, "strict_sensitivity_" + name


def main():
    from paper_tables import FILTERABLE, JOINT, TABLES, export

    parser = argparse.ArgumentParser(description="Rebuild COP-BC results by topic.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--figure", choices=["motivation", "single-pareto", "joint-pareto",
                                             "sensitivity", "stability", "all"],
                        help="Show or save figures (default: all)")
    action.add_argument("--table", choices=[*TABLES, "all"], help="Print or save tables")
    action.add_argument("--summary", action="store_true", help="Print results without plotting")
    parser.add_argument("--dataset", choices=NAMES,
                        help="Filter summaries, Pareto plots, performance comparisons or BC sensitivity tables")
    parser.add_argument("--output-dir", type=Path, help="Save figure PDFs or table CSVs here")
    args = parser.parse_args()
    if args.dataset:
        if (not args.summary and args.figure not in ("single-pareto", "joint-pareto")
                and args.table not in FILTERABLE):
            parser.error("Use --dataset with --summary, a Pareto plot, a performance comparison or a sensitivity table")
        if (args.figure == "joint-pareto" or args.table == "joint-performance") and args.dataset not in JOINT:
            parser.error("This dataset has no intersectional experiment")
    if args.summary and args.output_dir:
        parser.error("--summary prints to the terminal only")
    if args.output_dir and args.output_dir.resolve() == ROOT.resolve():
        parser.error("Choose an output directory separate from the archived results")
    if args.table:
        export(args.table, args.output_dir, args.dataset)
        return
    runs = load_runs([args.dataset] if args.dataset else NAMES)
    if args.summary:
        summary(runs)
        return

    import matplotlib as mpl
    if args.output_dir:
        mpl.use("Agg")
        args.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 11, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.axisbelow": True, "axes.linewidth": .7,
                         "axes.edgecolor": "#3c4651", "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    plots = {
        "motivation": motivation(runs),
        "single-pareto": tradeoff(runs, "single"),
        "joint-pareto": tradeoff(runs, "joint"),
        "sensitivity": sensitivity(),
        "stability": stability(),
    }
    for topic in (plots if args.figure in (None, "all") else [args.figure]):
        for fig, name in plots[topic]:
            if args.output_dir:
                path = args.output_dir / (name + ".pdf")
                fig.savefig(path, metadata={"CreationDate": None})
                plt.close(fig)
                print(path)
    if not args.output_dir:
        plt.show()


if __name__ == "__main__":
    main()
