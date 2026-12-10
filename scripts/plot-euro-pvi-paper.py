#!/usr/bin/env python3
"""Compare four-state and pooled binary E006c error at matched coverage."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e004a_analysis


BUDGETS = (0, 25, 50, 100, 250)
DRAWS = (0, 1, 2, 3, 4)
SOURCES = (
    ("road-waymo", "ROAD-Waymo", "o", "-", "#18688c"),
    ("loki", "LOKI", "s", "--", "#a45019"),
    ("joint", "Joint", "^", ":", "#76549b"),
)
FOUR_STATE_METRICS = ("assessment_macro_f1", "coverage_5pct", "achieved_error_5pct")
COVERAGE_LEVELS = (30, 60)
ERROR_TARGET = 0.05


def read_summary(path, expected_sources):
    data = json.loads(path.read_text())
    if data.get("status") != "complete":
        raise ValueError(f"Incomplete E006c summary: {path}")
    if set(data.get("budgets", ())) != set(BUDGETS[1:]) or data.get("draws") != list(DRAWS):
        raise ValueError(f"Unexpected E006c budgets or draws: {path}")

    rows = {}
    for row in data["summary"]:
        key = (row["source"], row["budget"])
        if key in rows:
            raise ValueError(f"Duplicate E006c summary row {key}: {path}")
        rows[key] = row
    for source in expected_sources:
        for budget in BUDGETS:
            row = rows[source, budget]
            expected_n = 1 if budget == 0 else len(DRAWS)
            if row["n"] != expected_n:
                raise ValueError(f"Expected {expected_n} draws for {source} at {budget}: {path}")
            for metric in FOUR_STATE_METRICS:
                if row.get(f"{metric}_mean") is None:
                    raise ValueError(f"Missing {metric} mean for {source} at {budget}: {path}")
                sd = row.get(f"{metric}_sd")
                if (budget == 0 and sd is not None) or (budget > 0 and sd is None):
                    raise ValueError(f"Unexpected {metric} SD for {source} at {budget}: {path}")
    return data, rows


def prediction_folder(run_dir, source, budget, draw):
    name = "zero-source-head" if budget == 0 else f"budget-{budget:04d}-draw-{draw:02d}"
    parent = run_dir / "loki" if source == "loki" else run_dir / "confidence-inputs" / source
    return parent / name


def collapse_crossing(tracks):
    collapsed = []
    for row in tracks:
        logits = np.asarray(row["logits"], dtype=np.float64)
        targets = np.asarray(row["targets"])
        gt = np.asarray(row["gt_valid"], dtype=bool)
        if (logits.shape != (len(targets), 4) or gt.shape != targets.shape
                or not np.isfinite(logits).all() or not gt.any()
                or ((targets[gt] < 0) | (targets[gt] > 3)).any()):
            raise ValueError("Invalid four-state E006c prediction archive")
        other = np.logaddexp.reduce(logits[:, :3], axis=1)
        binary_logits = np.column_stack((other, logits[:, 3])).astype(np.float32)
        collapsed.append(row | {"logits": binary_logits,
                                "targets": (targets == 3).astype(np.int64)})
    if not collapsed:
        raise ValueError("Empty E006c prediction archive")
    return collapsed


def verify_population(reference, candidate, context):
    reference = {row["locator"]: row for row in reference}
    candidate = {row["locator"]: row for row in candidate}
    if reference.keys() != candidate.keys():
        raise ValueError(f"E006c track population mismatch: {context}")
    for locator, row in reference.items():
        other = candidate[locator]
        if (row["group"] != other["group"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"E006c labels or masks differ for {locator}: {context}")


def binary_population(tracks):
    arrays = {key: [] for key in ("scores", "predicted", "targets", "weights", "track", "group_ids")}
    groups = {}
    for index, row in enumerate(tracks):
        logits = row["logits"].astype(np.float64)
        targets = row["targets"]
        gt = row["gt_valid"]
        selected = logits[gt]
        labels = targets[gt]
        shifted = selected - selected.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        count = len(labels)
        arrays["scores"].append(probabilities.max(axis=1))
        arrays["predicted"].append(selected.argmax(axis=1))
        arrays["targets"].append(labels)
        arrays["weights"].append(np.full(count, 1.0 / count))
        arrays["track"].append(np.full(count, index, dtype=np.int64))
        group_id = groups.setdefault(row["group"], len(groups))
        arrays["group_ids"].append(np.full(count, group_id, dtype=np.int64))
    population = {key: np.concatenate(value) for key, value in arrays.items()}
    population.update(track_count=len(tracks), group_count=len(groups),
                      frame_count=len(population["scores"]))
    return population


def accepted_metrics(population, threshold, reject_all=False):
    accepted = (np.zeros(population["frame_count"], dtype=bool) if reject_all
                else population["scores"] >= threshold)
    weights = population["weights"]
    accepted_mass = float(weights[accepted].sum())
    error_mass = float(weights[accepted & (population["predicted"] != population["targets"])].sum())
    return {"coverage": accepted_mass / population["track_count"],
            "error": error_mass / accepted_mass if accepted_mass else None}


def fixed_coverage(population):
    curve = e004a_analysis._curve(population)
    results = {}
    for level in COVERAGE_LEVELS:
        index = np.searchsorted(curve["coverage"], level / 100)
        results[str(level)] = {key: float(curve[key][index]) for key in ("coverage", "error")}
    return results


def replay_binary(development, assessment):
    development = collapse_crossing(development)
    assessment = collapse_crossing(assessment)
    metrics = prediction_metrics(assessment, 2)["track_weighted"]
    dev_population = binary_population(development)
    assessment_population = binary_population(assessment)
    threshold, reject_all = e004a_analysis._choose_threshold(
        e004a_analysis._curve(dev_population), ERROR_TARGET)
    if reject_all:
        raise ValueError("No development prediction met the 5% binary error target")
    development_at_cutoff = accepted_metrics(dev_population, threshold)
    assessment_at_cutoff = accepted_metrics(assessment_population, threshold)
    if development_at_cutoff["error"] > ERROR_TARGET + 1e-12:
        raise ValueError("Binary development cutoff exceeds the declared error target")
    if assessment_at_cutoff["error"] is None:
        raise ValueError("Binary assessment cutoff accepted no frames")
    return {"binary_macro_f1": metrics["macro_f1"],
            "development_threshold": threshold,
            "development_coverage": development_at_cutoff["coverage"],
            "development_error": development_at_cutoff["error"],
            "coverage": assessment_at_cutoff["coverage"],
            "error": assessment_at_cutoff["error"],
            "binary_fixed_coverage": fixed_coverage(assessment_population)}


def make_results(road_joint_path, loki_path, road_joint_data, loki_data):
    run_dirs = {"road-waymo": road_joint_path.parent, "joint": road_joint_path.parent,
                "loki": loki_path.parent}
    metadata = {"road-waymo": road_joint_data, "joint": road_joint_data, "loki": loki_data}
    canonical = {"development": None, "assessment": None}
    results = []
    for source, *_ in SOURCES:
        source_results = [row for row in metadata[source]["results"] if row["source"] == source]
        result_rows = {(row["budget"], row["draw"]): row for row in source_results}
        expected = {(0, None)} | {(budget, draw) for budget in BUDGETS[1:] for draw in DRAWS}
        if len(result_rows) != len(source_results) or set(result_rows) != expected:
            raise ValueError(f"Incomplete or duplicate selected E006c fits for {source}")
        for budget in BUDGETS:
            draws = (None,) if budget == 0 else DRAWS
            for draw in draws:
                if (budget, draw) not in result_rows:
                    raise ValueError(f"Missing selected E006c result for {source} budget {budget} draw {draw}")
                folder = prediction_folder(run_dirs[source], source, budget, draw)
                development_path = folder / "development-predictions.npz"
                assessment_path = folder / "assessment-predictions.npz"
                if not development_path.is_file() or not assessment_path.is_file():
                    raise FileNotFoundError(f"Missing saved E006c predictions under {folder}")
                development = load_predictions(development_path)
                assessment = load_predictions(assessment_path)
                if len(development) != 194 or len(assessment) != 469:
                    raise ValueError(f"Unexpected Euro-PVI split sizes under {folder}")
                for split, tracks in (("development", development), ("assessment", assessment)):
                    if canonical[split] is None:
                        canonical[split] = tracks
                    else:
                        verify_population(canonical[split], tracks, f"{source}, {budget}, draw {draw}, {split}")
                results.append({"source": source, "budget": budget, "draw": draw,
                                **replay_binary(development, assessment),
                                "four_state_fixed_coverage": fixed_coverage(e004a_analysis._population(assessment)),
                                "development_predictions": str(development_path),
                                "assessment_predictions": str(assessment_path)})

    summary = []
    for source, *_ in SOURCES:
        for budget in BUDGETS:
            rows = [row for row in results if row["source"] == source and row["budget"] == budget]
            item = {"source": source, "budget": budget, "n": len(rows),
                    "draws": [row["draw"] for row in rows]}
            for metric in ("binary_macro_f1", "coverage", "error"):
                values = np.asarray([row[metric] for row in rows], dtype=np.float64)
                item[f"{metric}_mean"] = float(values.mean())
                item[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
            for label_set in ("four_state", "binary"):
                for level in COVERAGE_LEVELS:
                    metric = f"{label_set}_error_at_{level}"
                    values = np.array([row[f"{label_set}_fixed_coverage"][str(level)]["error"]
                                       for row in rows])
                    item[f"{metric}_mean"] = float(values.mean())
                    item[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
            summary.append(item)
    return results, summary


def plot(summary, *, fold_figure=None, sources=SOURCES):
    root = Path(__file__).resolve().parents[1]
    paths = ([fold_figure.with_suffix(f".{extension}") for extension in ("pdf", "png", "svg")]
             if fold_figure is not None else [
                 root / "paper/manuscript/figures/euro-pvi-budgets.pdf",
                 root / "outputs/paper/euro-pvi-budgets.png"])

    rows = {(row["source"], row["budget"]): row for row in summary}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))
    x = np.arange(len(BUDGETS))
    for ax, label_set, title in zip(axes, ("four_state", "binary"), ("Four-state", "Binary crossing")):
        metric = f"{label_set}_error_at_60"
        for source, _, marker, linestyle, color in sources:
            values = [rows[source, budget] for budget in BUDGETS]
            if fold_figure is None:
                errors = [100 * row[f"{metric}_mean"] for row in values]
                deviations = [100 * row[f"{metric}_sd"] for row in values[1:]]
                ax.errorbar(x[1:], errors[1:], yerr=deviations, fmt="none", ecolor=color,
                            elinewidth=0.8, capsize=2, zorder=2)
            else:
                errors = [100 * row[metric]["pooled"]["error"] for row in values]
                low, high = ([100 * row[metric]["fold_range"][edge] for row in values]
                             for edge in (0, 1))
                ax.errorbar(x, errors, yerr=[np.asarray(errors) - low, np.asarray(high) - errors],
                            fmt="none", ecolor=color, alpha=0.46, elinewidth=0.7, capsize=2, zorder=2)
            ax.plot(x, errors, marker=marker, linestyle=linestyle, color=color,
                    linewidth=1.0, markersize=4, markeredgewidth=0.6, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
        ax.set_xticks(x, BUDGETS, fontsize=9)
        ax.tick_params(axis="y", labelsize=9, length=2)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Error at 60% coverage (%)", fontsize=9)
    fig.supxlabel("Labeled fitting tracks", y=0.02, fontsize=9)
    handles = [Line2D([], [], color=color, marker=marker, linestyle=linestyle,
                      linewidth=1.0, markersize=4, label=label)
               for _, label, marker, linestyle, color in sources]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(handles), frameon=False, fontsize=9, handlelength=1.7, columnspacing=1.0)
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.22, top=0.77, wspace=0.21)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=240, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("road_joint_summary", type=Path)
    parser.add_argument("loki_summary", type=Path)
    args = parser.parse_args()

    road_joint_data, rows = read_summary(args.road_joint_summary, ("road-waymo", "joint"))
    loki_data, loki_rows = read_summary(args.loki_summary, ("loki",))
    road_plan = args.road_joint_summary.parent / "subset-plans.json"
    loki_plan = args.loki_summary.parent / "subset-plans.json"
    if (not road_plan.is_file() or not loki_plan.is_file()
            or road_plan.read_bytes() != loki_plan.read_bytes()):
        raise ValueError("ROAD/Joint and LOKI runs must use the same saved paired draw plan")
    rows.update(loki_rows)
    if {source for source, _ in rows} != {source for source, *_ in SOURCES}:
        raise ValueError("The inputs must contain ROAD-Waymo, LOKI and Joint summaries")

    details, summary = make_results(args.road_joint_summary, args.loki_summary, road_joint_data, loki_data)
    root = Path(__file__).resolve().parents[1]
    replay_path = root / "outputs/experiments/E006c/euro-pvi-pooled-binary-budget-replay.json"
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(json.dumps({
        "status": "complete",
        "label_set": "Crossing versus Not crossing",
        "probabilities": "p(Crossing) versus the sum of the other three class probabilities",
        "threshold": "Choose on the 194 development tracks using the shared E004a 5% error policy; apply unchanged to 469 assessment tracks",
        "fixed_coverage": "On assessment, take the highest-confidence predictions until the requested track-weighted coverage is reached; keep score ties together",
        "four_state_run_summaries": {"road_waymo_joint": str(args.road_joint_summary),
                                     "loki": str(args.loki_summary)},
        "results": details,
        "summary": summary,
    }, indent=2, allow_nan=False) + "\n")
    plot(summary)
    print(f"Wrote {replay_path}")


if __name__ == "__main__":
    main()
