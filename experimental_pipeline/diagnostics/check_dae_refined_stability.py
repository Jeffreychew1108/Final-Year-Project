"""Fixed-settings, post-evaluation diagnostic repeat of the refined DAE control.

This supplement is not a predeclared robustness gate or another model search.
Neither settings, primary results nor selection are changed after test exposure.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
CORE = WORKSPACE / "studies/metropt3_dae_tuning"
sys.path.insert(0, str(CORE))
import dae_selection as selection
import tune_dae as tune

PRIMARY = CORE / "results/2026-10-27"
SETTINGS = dict(config_id="a3_n0.1_lr0.001", kind="mse", window_minutes=30, training_quantile=.99, seeds=[0, 1])


def validate_control(row):
    for key in ["config_id", "kind", "window_minutes", "training_quantile"]:
        if row.get(key) != SETTINGS[key]:
            raise ValueError(f"The fixed primary refined-control setting differs: {key}")


def guard_parent(primary: Path) -> dict:
    frozen_path, evaluation_path = primary / "frozen_manifest.json", primary / "evaluation_manifest.json"
    frozen = json.loads(frozen_path.read_text())
    tune.verify_frozen(frozen)
    evaluation = json.loads(evaluation_path.read_text())
    if evaluation.get("frozen_manifest_sha256") != tune.sha256(frozen_path):
        raise ValueError("Parent evaluation does not match its primary frozen manifest.")
    for filename, digest in evaluation["artifact_sha256"].items():
        if not Path(filename).is_file() or tune.sha256(filename) != digest:
            raise ValueError(f"Parent evaluation artifact changed: {filename}")
    return {"frozen_manifest_sha256": tune.sha256(frozen_path), "evaluation_manifest_sha256": tune.sha256(evaluation_path)}


def derive_fixed_scores(frames, errors, model):
    scores = {split: selection.smooth(frame, model.score_errors(errors[split], "mse"), 30)
              for split, frame in frames.items()}
    return scores, float(np.quantile(scores["train"], .99))


def freeze_protocol(primary: Path, output: Path, protocol: dict) -> dict:
    parent = guard_parent(primary)
    selected = json.loads((primary / "selection.json").read_text())["tracks"]["refined_baseline"]
    validate_control(selected)
    paths = [Path(__file__), primary / "selection.json", primary / "evaluation_summary.json",
             primary / "protocol.json", CORE / "dae_model.py", CORE / "dae_selection.py", CORE / "tune_dae.py"]
    fixed = dict(
        status="post-evaluation diagnostic supplement only",
        primary_test_was_already_evaluated=True, predeclared_robustness_gate=False,
        hyperparameter_search=False, model_promotion=False, best_seed_selection=False,
        settings=SETTINGS,
        architecture=[7, 16, 8, 3, 8, 16, 7], gaussian_noise_std=.1,
        optimizer="Adam", learning_rate=.001, training=protocol["training"],
        fitting="Unmodified original source.fit_autoencoder; same train-only clean chronological last15% monitor",
        threshold="Per-seed np.quantile(causal_30minute_median(training_raw_MSE), .99)",
        primary_seed42="Existing refined_baseline metrics/events read only; no refit or re-inference",
        seeds=[0, 1], parent=parent,
        gated_artifact_sha256={str(path.resolve()): tune.sha256(path) for path in paths},
        primary_frozen_manifest_valid_before_fits=True, parent_evaluation_manifest_valid_before_fits=True,
        interpretation="Report every requested seed and all ranges. Do not promote a favourable test seed or change primary selection.",
    )
    path = output / "supplementary_protocol.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if {k: v for k, v in existing.items() if k != "created_at"} != fixed:
            raise ValueError("Existing immutable supplementary protocol differs.")
        return existing
    output.mkdir(parents=True, exist_ok=True)
    fixed["created_at"] = datetime.now(timezone.utc).isoformat()
    tune.write_json(path, fixed)
    tune.write_json(output / "before_fit_gating.json", dict(
        supplementary_protocol_sha256=tune.sha256(path), verified_at=datetime.now(timezone.utc).isoformat(),
        parent=parent, diagnostic_only=True, settings_changed=False,
    ))
    return fixed


def verify_supplement(primary, output, fixed):
    if json.loads((output / "supplementary_protocol.json").read_text()) != fixed:
        raise ValueError("Supplementary protocol changed.")
    if guard_parent(primary) != fixed["parent"]:
        raise ValueError("Parent manifest identity changed.")
    for filename, digest in fixed["gated_artifact_sha256"].items():
        if tune.sha256(filename) != digest:
            raise ValueError(f"Supplement source/parent artifact changed: {filename}")


def evaluate_metric(frame, scores, errors, threshold, windows, deadlines, baseline):
    exact = selection.threshold_metrics(frame, scores, [threshold], windows, deadlines).iloc[0].to_dict()
    pred = frame[baseline.CONTEXT_COLUMNS].copy().reset_index(drop=True)
    pred["anomaly_score"], pred["is_anomaly"] = scores, scores > threshold
    pred["top_sensor"] = np.asarray(baseline.FEATURES)[errors.argmax(axis=1)]
    pred, episodes = baseline.build_alert_episodes(pred)
    if len(episodes) != exact["total_episodes"]:
        raise ValueError("Episode count mismatch.")
    return exact, baseline.event_summary(pred, windows)


def diagnostic_checks(metrics, events, protocol):
    validation = tune.high_recall_checks(metrics["validation"], protocol["high_recall_validation_floors"])
    tests = tune.test_constraints(metrics["test"], events["test"], protocol["test_goals_audit_only"])
    precision90 = tests.pop("precision_90")
    coverage_keys = ["tp", "window_tp_0", "window_tp_1", "first_alert_delay_0", "first_alert_delay_1", "events_detected"]
    coverage = {key: tests[key] for key in coverage_keys}
    return dict(
        validation_high_recall_floor_checks=validation, validation_all_high_recall_floors=all(validation.values()),
        test_floor_checks_except_precision90=tests, test_all_floors_except_precision90=all(tests.values()),
        test_coverage_and_deadline_checks=coverage, test_all_coverage_and_deadline_floors=all(coverage.values()),
        test_precision90_goal=precision90,
        interpretation="Diagnostic comparison with existing IF floors and90% goal; no selection or promotion.",
    )


def prefix_reload_checks(model, model_path, frames, values, errors, scores, threshold):
    reloaded = model.keras.saving.load_model(model_path)
    checks = []
    for split in ["train", "validation", "test"]:
        for requested in [2048, 4096]:
            n = min(requested, len(frames[split]))
            prefix_errors = model.sensor_errors(reloaded, values[split][:n])
            prefix_scores = selection.smooth(frames[split].iloc[:n], model.score_errors(prefix_errors, "mse"), 30)
            row = dict(split=split, prefix_rows=n,
                reloaded_errors_exact=bool(np.array_equal(prefix_errors, errors[split][:n])),
                causal_scores_exact=bool(np.array_equal(prefix_scores, scores[split][:n])),
                flags_exact=bool(np.array_equal(prefix_scores > threshold, scores[split][:n] > threshold)))
            checks.append(row)
    if not all(row["reloaded_errors_exact"] and row["causal_scores_exact"] and row["flags_exact"] for row in checks):
        raise ValueError("Reload/prefix equivalence failed.")
    return checks


def main():
    primary, output = PRIMARY, PRIMARY / "refined_control_repeat"
    protocol = json.loads((primary / "protocol.json").read_text())
    fixed = freeze_protocol(primary, output, protocol)
    verify_supplement(primary, output, fixed)
    model, _, baseline = tune.dependencies(protocol)
    metric_rows, event_rows, seed_checks, prefix_rows = [], [], [], []
    # Seed42 is copied only from previously completed primary metric/event tables.
    existing_metrics, existing_events = {}, {}
    for split in ["validation", "test"]:
        folder = primary / "evaluation/refined_baseline"
        existing_metrics[split] = pd.read_csv(folder / f"{split}_metrics.csv", float_precision="round_trip").iloc[0].to_dict()
        existing_events[split] = pd.read_csv(folder / f"{split}_failure_events.csv", float_precision="round_trip")
        metric_rows.append(dict(existing_metrics[split], seed=42, provenance="existing_primary_evaluation"))
        event_rows.append(existing_events[split].assign(seed=42, provenance="existing_primary_evaluation"))
    seed_checks.append(dict(seed=42, **diagnostic_checks(existing_metrics, existing_events, protocol)))
    frames = values = None
    for seed in [0, 1]:
        verify_supplement(primary, output, fixed)
        print(f"SUPPLEMENT_FIT_START seed={seed} fixed=MSE/window30/q0.99 post_evaluation_diagnostic_only=True", flush=True)
        state = model.prepare_model("a3_n0.1_lr0.001", output, seed)
        print(f"SUPPLEMENT_NETWORK_READY seed={seed} epochs={state['history']['epochs_run']} restored={state['history']['restored_epoch']}", flush=True)
        if frames is None:
            data_dir = Path(protocol["data_dir"])
            metadata = json.loads((data_dir / "preprocessing_metadata.json").read_text())
            scaler = json.loads((data_dir / "scaler_parameters.json").read_text())
            frames = {name: baseline.read_split(data_dir, name, metadata) for name in ["train", "validation", "test"]}
            values = {name: model.standardise(frame, scaler) for name, frame in frames.items()}
        network = model.keras.saving.load_model(state["model_path"])
        with np.load(state["errors_path"]) as archive:
            errors = {name: archive[name] for name in ["train", "validation"]}
        errors["test"] = model.sensor_errors(network, values["test"])
        scores, threshold = derive_fixed_scores(frames, errors, model)
        seed_folder = output / f"diagnostics/seed_{seed}"
        tune.write_json(seed_folder / "fixed_settings.json", dict(seed=seed, **{key: value for key, value in SETTINGS.items() if key != "seeds"},
            threshold=threshold, model_manifest_sha256=tune.sha256(state["manifest_path"]), post_evaluation_diagnostic_only=True))
        metrics, events = {}, {}
        for split in ["validation", "test"]:
            windows = metadata["failure_windows"]
            if split == "validation":
                deadlines = protocol["high_recall_validation_floors"]["first_alert_deadlines"]
            else:
                observed = [w for w in windows if frames[split].timestamp.between(w["Start"], w["End"]).any()]
                deadlines = [str(pd.Timestamp(w["Start"]) + pd.Timedelta(minutes=delay)) for w, delay in zip(observed, protocol["test_goals_audit_only"]["first_alert_delays_minutes"])]
            metric, event = evaluate_metric(frames[split], scores[split], errors[split], threshold, windows, deadlines, baseline)
            metric = dict(metric, split=split, seed=seed, provenance="post_evaluation_fixed_control_repeat")
            metrics[split], events[split] = metric, event
            baseline.write_csv(pd.DataFrame([metric]), seed_folder / f"{split}_metrics.csv")
            baseline.write_csv(event, seed_folder / f"{split}_failure_events.csv")
            metric_rows.append(metric)
            event_rows.append(event.assign(seed=seed, provenance="post_evaluation_fixed_control_repeat"))
        checks = diagnostic_checks(metrics, events, protocol)
        seed_checks.append(dict(seed=seed, **checks))
        tune.write_json(seed_folder / "diagnostic_checks.json", checks)
        reload_checks = prefix_reload_checks(model, state["model_path"], frames, values, errors, scores, threshold)
        prefix_rows.extend(dict(seed=seed, **row) for row in reload_checks)
        baseline.write_csv(pd.DataFrame(reload_checks), seed_folder / "prefix_reload_checks.csv")
        verify_supplement(primary, output, fixed)
        print(f"SUPPLEMENT_SEED_DONE seed={seed} threshold={threshold:.9g} testP={metrics['test']['precision']:.6f} testR={metrics['test']['recall']:.6f} testF1={metrics['test']['f1']:.6f} JulyTP={metrics['test']['window_tp_1']}", flush=True)
    metrics_table, events_table = pd.DataFrame(metric_rows), pd.concat(event_rows, ignore_index=True)
    baseline.write_csv(metrics_table, output / "all_seed_metrics.csv")
    baseline.write_csv(events_table, output / "all_seed_failure_events.csv")
    baseline.write_csv(pd.DataFrame(prefix_rows), output / "prefix_reload_checks.csv")
    ranges = {split: {key: {"min": float(group[key].min()), "max": float(group[key].max())}
        for key in ["precision", "recall", "f1", "ap", "tp", "window_tp_0", "window_tp_1", "total_episodes", "pure_outside_episodes", "any_outside_episodes"]}
        for split, group in metrics_table.groupby("split")}
    test_events = events_table.loc[events_table["split"].eq("test")]
    event_comparison = []
    for seed in [42, 0, 1]:
        group = test_events.loc[test_events.seed.eq(seed)]
        june, july = group.iloc[0], group.iloc[1]
        june_delay = june.first_alert_delay_minutes
        event_comparison.append(dict(seed=seed,
            june_delay_minutes=float(june_delay) if pd.notna(june_delay) else None,
            june_delay_exceeds_retained_if_5_85=bool(pd.isna(june_delay) or june_delay > 5.85 + 1e-12),
            june_tp=int(june.flagged_reference_observations), june_reference_rows=int(june.reference_observations),
            july_delay_minutes=float(july.first_alert_delay_minutes) if pd.notna(july.first_alert_delay_minutes) else None,
            july_tp=int(july.flagged_reference_observations), july_reference_rows=int(july.reference_observations),
            july_full_coverage=bool(july.flagged_reference_observations == july.reference_observations)))
    verify_supplement(primary, output, fixed)
    summary = dict(status="completed post-evaluation diagnostic only", seeds_reported=[42, 0, 1], new_fit_seeds=[0, 1],
        settings=SETTINGS, predeclared_robustness_gate=False, hyperparameter_search=False,
        selection_changed=False, model_promoted=False, best_seed_selection=False,
        primary_seed42_reused_existing_metrics_only=True, parent_manifest_hashes_unchanged=fixed["parent"],
        ranges=ranges, test_event_comparison=event_comparison, seed_diagnostic_checks=seed_checks,
        all_prefix_reload_checks_passed=True, supplementary_protocol_sha256=tune.sha256(output / "supplementary_protocol.json"),
        completed_at=datetime.now(timezone.utc).isoformat(),
        interpretation="Supplement observed after promising control test results; report all seeds without any primary model promotion or independent generalisation claim.")
    tune.write_json(output / "supplementary_summary.json", summary)
    files = [p for p in output.rglob("*") if p.is_file() and p.name != "supplementary_manifest.json"]
    tune.write_json(output / "supplementary_manifest.json", dict(parent=fixed["parent"],
        artifact_sha256={str(path.resolve()): tune.sha256(path) for path in files}))
    print("SUPPLEMENT_EOF_READY seeds=0,1 diagnostic_only=True primary_results_unchanged=True", flush=True)
    print(json.dumps(tune.json_safe(dict(ranges=ranges, test_event_comparison=event_comparison))), flush=True)


if __name__ == "__main__":
    main()
