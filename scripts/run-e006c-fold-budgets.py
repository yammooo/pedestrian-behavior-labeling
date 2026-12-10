"""Run the 25/50/250-track fits for the saved five-fold E006c Euro-PVI plan."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch


BASE_SCRIPT = Path("scripts/run-e006c-split-sensitivity.py")
FOLD_ROOT = Path("outputs/experiments/E006c/split-sensitivity-20261205")
OUTPUT = Path("outputs/experiments/E006c/split-budget-20261205")
BUDGETS = (25, 50, 250)
SOURCES = ("road-waymo", "loki", "joint")


def _base_module():
    spec = importlib.util.spec_from_file_location("e006c_split_sensitivity", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"Preserving existing outputs; use a fresh root: {OUTPUT}")
    base = _base_module()
    saved_fold_plan = json.loads((FOLD_ROOT / "fold-plan.json").read_text())
    args = SimpleNamespace(inputs_root=base.INPUT_ROOT, e006b_summary=base.E006B_SUMMARY)
    loaded, checkpoint_evidence = base._load_inputs(args)
    reference = loaded["road-waymo"]
    _, folds = base._plan_folds(reference, saved_fold_plan["fold_seed"])

    if saved_fold_plan["folds"] != folds:
        raise ValueError("Reconstructed timestamp fold plan differs from the saved plan")
    for source in SOURCES:
        base._same_population(reference, loaded[source])
    for fold in folds:
        draw = fold["evaluation_fold"]
        fit_pool = base._fold_rows(reference, set(fold["fit_groups"]))
        order = base.e004a_run.recording_round_robin(fit_pool, draw)
        expected = fold["fit_track_locators"]
        if [row["locator"] for row in order[:100]] != expected:
            raise ValueError(f"Fold {draw}: reconstructed first 100 differ from saved fit plan")

    OUTPUT.mkdir(parents=True)
    completed = []
    status_path = OUTPUT / "status.json"
    _write(OUTPUT / "fold-plan.json", saved_fold_plan)
    _write(status_path, {"status": "incomplete", "experiment": "E006c",
        "kind": "five-fold nested fitting-budget extension", "fits_expected": 45,
        "fits_completed": 0, "held_out_tests": False})

    for source in SOURCES:
        rows = loaded[source]
        checkpoint_path = base.INPUT_ROOT / "E005/runs" / Path(
            base.CHECKPOINTS[source]).relative_to("E005/runs")
        head = base._checkpoint_head(checkpoint_path)
        for fold in folds:
            draw = fold["evaluation_fold"]
            fit_pool = base._fold_rows(rows, set(fold["fit_groups"]))
            order = base.e004a_run.recording_round_robin(fit_pool, draw)
            # The sampled order defines nested subsets; sorting only restores E006c's input-row order.
            subsets = {budget: sorted(order[:budget], key=lambda row: row["locator"])
                       for budget in BUDGETS}
            fold_dir = OUTPUT / source / f"fold-{draw:02d}"
            fold_dir.mkdir(parents=True)
            dev_rows = base._fold_rows(rows, set(fold["validation_groups"]))
            eval_rows = base._fold_rows(rows, set(fold["evaluation_groups"]))
            population = {"development": base.e004a_run._population_summary(dev_rows),
                "development_calibration": base.e004a_run._population_summary(dev_rows),
                "assessment": base.e004a_run._population_summary(eval_rows),
                "assessment_audit": base.e004a_run._population_summary(eval_rows)}
            _write(fold_dir / "subset-plans.json", {
                "population": population,
                "protocol": {"fold": draw, "fit_draw_seed": draw,
                    "sampling": "E006c recording-round-robin; nested prefixes"},
                "fit_budgets": {str(budget): {
                    "budget": budget, "draw": draw,
                    "selected_tracks": [base.e004a_run._track_label_record(row)
                                        for row in subsets[budget]]}
                    for budget in BUDGETS}})

            manifest = {"source_checkpoint_sha256": checkpoint_evidence[source]["sha256"],
                "source_head": {"state_sha256": base.e004a_run._head_digest(
                    head["weight"], head["bias"])},
                "normalization": checkpoint_evidence[source]["normalization"],
                "derived_features": {
                    "training": {"sha256": checkpoint_evidence[source]["feature_sha256"]["training"]},
                    "validation": {"sha256": checkpoint_evidence[source]["feature_sha256"]["development"]}}}
            cache = {"head": head, "manifest": manifest, "root": fold_dir,
                "source_validation": base._prediction_rows(rows, use_source_logits=True)}
            plan = {"population": population, "protocol": {"fold": draw}}

            # Confirm per-model subsets stay identical to the shared timestamp-group draw.
            for budget, fit_rows in subsets.items():
                if len({row["locator"] for row in fit_rows}) != budget:
                    raise ValueError(f"{source} fold {draw} budget {budget}: duplicate track")
                if [row["locator"] for row in fit_rows] != sorted(
                        row["locator"] for row in fit_rows):
                    raise ValueError("Fit rows must retain E006c's sorted cached-row order")
                plan_row = {"budget": budget, "draw": draw,
                    "selected_tracks": [{"locator": row["locator"]} for row in fit_rows]}
                base.e004a_run._run_one(fold_dir, cache, fit_rows, dev_rows, eval_rows,
                    plan_row, plan, torch.device("cpu"), False, True,
                    experiment="E006c-split-budget", run_name_prefix="e006c-fold",
                    source=source, target="euro-pvi", wandb_enabled=False)
                completed.append({"source": source, "fold": draw, "budget": budget,
                    "fit_dir": str(fold_dir / f"budget-{budget:04d}-draw-{draw:02d}")})
                _write(status_path, {"status": "incomplete", "experiment": "E006c",
                    "kind": "five-fold nested fitting-budget extension", "fits_expected": 45,
                    "fits_completed": len(completed), "completed": completed,
                    "held_out_tests": False})
                print(f"Completed {len(completed)}/45: {source}, fold {draw}, n={budget}",
                    flush=True)

    _write(status_path, {"status": "complete", "experiment": "E006c",
        "kind": "five-fold nested fitting-budget extension", "fits_expected": 45,
        "fits_completed": len(completed), "completed": completed,
        "held_out_tests": False})


if __name__ == "__main__":
    run()
