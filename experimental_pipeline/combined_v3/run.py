"""Explore IF + DAE filters on a read-only MetroPT-3 dashboard cache."""
import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from implemented_pipeline.combined_v3 import Evidence, Policy, decision_margin, v3_policy
from analysis.build_final_model_comparison import compute, data, NAMES

RESULTS = ROOT / "results"
SOURCE = RESULTS / "2026-10-11/preprocessing"
PRIORITIES = (1.01, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.14, 1.16, 1.20)
LIMITS = (.20, .30, .40, .50, .60, .70, .80, .90, .95)
WINDOWS = (5, 10, 15, 30, 60)
DURATIONS = (30, 60, 120, 300, 600, 900, 1800, 3600)
QUANTILES = (.90, .95, .975, .99)
V2 = Policy()


def training_limits(path):
    cols = ["timestamp", "split", "COMP", "Oil_temperature"]
    train = pd.read_csv(path, usecols=cols, parse_dates=["timestamp"])
    expected = pd.read_csv(SOURCE / "temporal_split_summary.csv").set_index("split").loc["train"]
    if (not train.split.eq("train").all() or len(train) != expected.Observations
            or train.timestamp.min() != pd.Timestamp(expected.Start)
            or train.timestamp.max() != pd.Timestamp(expected.End)
            or train.timestamp.duplicated().any() or train.isna().any().any()
            or set(train.COMP) != {0, 1}):
        raise ValueError("Expected the original training split only")
    table = train.groupby("COMP").Oil_temperature.quantile(QUANTILES).unstack(0)
    table.columns = ["comp_0", "comp_1"]
    table = table.round(6)
    table["floor_c"] = table.max(axis=1)
    return table.rename_axis("quantile").reset_index()


def candidates(limits):
    # One-factor comparisons, the full static grid and three override families.
    yield "V2", "baseline", V2
    for i, s, w in product(PRIORITIES, LIMITS, WINDOWS):
        p = Policy(i, s, w)
        changed = [name for name in ("priority", "share_limit", "share_minutes")
                   if getattr(p, name) != getattr(V2, name)]
        if changed:
            yield f"IF{i:.2f}_oil{s:.2f}_{w}m", changed[0] if len(changed) == 1 else "joint", p
    for sec in DURATIONS:
        yield f"persist_{sec}s", "persistence", Policy(persistence_seconds=sec)
        for q in QUANTILES:
            floor = limits.loc[limits["quantile"] == q, "floor_c"].item()
            name = f"hot_{sec}s_q{q:g}"
            yield name, "thermal_persistence", Policy(persistence_seconds=sec, temperature_floor=floor)
            if q >= .975:
                for minutes in (5, 15, 30, 60):
                    if (minutes, sec, q) == (60, 60, .99):
                        yield "V3", "peak_persistence", v3_policy(floor)
                        continue
                    yield (f"peak_{minutes}m_{sec}s_q{q:g}", "peak_persistence",
                           Policy(persistence_seconds=sec, temperature_floor=floor, peak_minutes=minutes))


def read_split(db, split):
    errors = [f"dae_error_{s}" for s in data.SENSORS]
    columns = ["timestamp_ns", "segment_id", "reported_failure_reference", "if_score",
               "dae_score", "Oil_temperature", "combined_alert", "combined_v2_alert",
               "combined_v2_oil_share", "combined_v2_score", *errors]
    sql = f"SELECT {','.join(columns)} FROM records WHERE split=? ORDER BY timestamp_ns"
    f = pd.read_sql_query(sql, db, params=(split,))
    f["timestamp"] = pd.to_datetime(f.timestamp_ns, unit="ns")
    e = Evidence(f.timestamp_ns, f.segment_id, f.if_score, f.dae_score, f[errors],
                 data.SENSORS.index("Oil_temperature"), f.Oil_temperature)
    np.testing.assert_array_equal(e.agreed, f.combined_alert)
    np.testing.assert_allclose(e.score(V2), f.combined_v2_score, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(e.score(V2) > 1, f.combined_v2_alert)
    np.testing.assert_allclose(e.median_share(30), f.combined_v2_oil_share, equal_nan=True)
    return f, e


def sweep(f, e, windows, policies, split):
    # Only V1 positives can ever pass. Preserve original row adjacency for episodes.
    ix = np.flatnonzero(e.agreed)
    reset = e.reset[ix] | np.r_[True, np.diff(ix) != 1]
    y = f.reported_failure_reference.to_numpy(bool)
    ref = y[ix]
    event_masks = []
    union = np.zeros(len(y), dtype=bool)
    for window in windows:
        t = pd.Timestamp(window["Start"]).value
        mask = (e.times >= t) & (e.times <= pd.Timestamp(window["End"]).value)
        if mask.any():
            event_masks.append((t, np.flatnonzero(mask[ix]), int(mask.sum())))
            union |= mask
    np.testing.assert_array_equal(y, union)
    if len(event_masks) != 2:
        raise ValueError("Expected two documented events in each split")
    forest, age = e.forest[ix], e.age[ix]
    temperatures = {m: e.temperature_stat(m)[ix] for m in {p.peak_minutes for _, _, p in policies}}
    shares = {w: e.median_share(w)[ix] for w in WINDOWS}
    rows = []
    for name, family, p in [("V1", "baseline", None), *policies]:
        flag = (np.ones(len(ix), bool) if p is None else
                decision_margin(forest, shares[p.share_minutes], age, temperatures[p.peak_minutes], p) > 1)
        start = flag & (reset | ~np.r_[False, flag[:-1]])
        total = int(start.sum())
        ids = np.cumsum(start)
        outside = total - len(np.unique(ids[flag & ref]))
        tp, fp = int((flag & ref).sum()), int((flag & ~ref).sum())
        fn = int(y.sum()) - tp
        cov, delays = [], []
        for t, positions, size in event_masks:
            hits = positions[flag[positions]]
            cov.append(len(hits) / size)
            delays.append((e.times[ix[hits[0]]] - t) / 1e9 if len(hits) else np.inf)
        rows.append(dict(rule=name, family=family, split=split, **(asdict(p) if p else {}),
                         tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else 0.,
                         recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                         episodes=total, outside_episodes=outside,
                         first_coverage=cov[0], second_coverage=cov[1],
                         first_delay_s=delays[0], second_delay_s=delays[1],
                         macro_coverage=np.mean(cov)))
    out = pd.DataFrame(rows)
    v1 = out.loc[out.rule == "V1"].iloc[0]
    v2 = out.loc[out.rule == "V2"].iloc[0]
    out["meets_targets"] = ((out.precision >= .90) & (out.recall >= v2.recall)
                            & (out.first_coverage >= .90) & (out.second_coverage >= .90)
                            & (out.first_delay_s <= v1.first_delay_s)
                            & (out.second_delay_s <= v1.second_delay_s))
    return out


def validation_choice(table):
    """Keep the validation-only decision separate from retrospective selection."""
    if set(table.split) != {"validation"}:
        raise ValueError("Selection may only use validation")
    valid = table[table.meets_targets]
    return valid.sort_values(["macro_coverage", "outside_episodes", "episodes", "precision", "rule"],
                             ascending=[False, True, True, False, True]).iloc[0].rule


def shortlist(validation, replay):
    """Exploratory ranking only. Both splits have been seen."""
    eligible = validation[validation.meets_targets].merge(
        replay[replay.meets_targets], on="rule", suffixes=("_val", "_replay"), validate="1:1")
    result = pd.DataFrame({
        "rule": eligible.rule,
        "four_event_macro": (eligible.macro_coverage_val + eligible.macro_coverage_replay) / 2,
        "outside_episodes": eligible.outside_episodes_val + eligible.outside_episodes_replay,
        "total_episodes": eligible.episodes_val + eligible.episodes_replay,
        "outside_readings": eligible.fp_val + eligible.fp_replay,
        "persistence_seconds": eligible.persistence_seconds_val,
        "validation_precision": eligible.precision_val,
        "replay_precision": eligible.precision_replay,
        "july_coverage": eligible.second_coverage_replay,
    })
    return result.sort_values(["four_event_macro", "outside_episodes", "total_episodes",
                               "outside_readings", "persistence_seconds", "rule"],
                              ascending=[False, True, True, True, False, True])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=data.DEFAULT_DB)
    parser.add_argument("--train", type=Path, help="Recalculate oil cutoffs from metropt3_train.csv.gz")
    parser.add_argument("--out", type=Path, default=RESULTS / "latest/combined_v3")
    args = parser.parse_args()
    limits = (training_limits(args.train) if args.train else
              pd.read_csv(RESULTS / "combined_v3/training_limits.csv", float_precision="round_trip"))
    policies = list(candidates(limits))
    lookup = {name: p for name, _, p in policies}
    windows = pd.read_csv(SOURCE / "reported_failure_windows.csv").to_dict("records")
    published = pd.read_csv(RESULTS / "final_comparison/model_comparison.csv")
    summaries, events, grids, audit, sensitivity = [], [], [], [], []
    with data._connection(args.db) as db:
        for split in ("validation", "test"):
            f, e = read_split(db, split)
            grid = sweep(f, e, windows, policies, split)
            # A separate robustness check. These variants are excluded from selection.
            nearby = [(f"offset_{d:+.2f}C", "sensitivity",
                       v3_policy(round(lookup["V3"].temperature_floor + d, 6)))
                      for d in (-1, -.5, -.25, -.1, 0, .1, .25, .5, 1)]
            sensitivity.append(sweep(f, e, windows, [policies[0], *nearby], split).iloc[2:])
            if split == "validation":
                winner = validation_choice(grid)
                print("Validation-only comparator:", winner)
            grid["validation_choice"] = grid.rule.eq(winner)
            grids.append(grid)
            for name in dict.fromkeys(["V1", "V2", "V3", winner]):
                score = e.v1 if name == "V1" else e.score(lookup[name])
                flags = score > 1
                row, timing = compute(f, score, flags, windows)
                fast = grid.loc[grid.rule == name].iloc[0]
                for k in ("tp", "fp", "fn", "precision", "recall", "f1"):
                    np.testing.assert_allclose(row[k], fast[k])
                np.testing.assert_equal(row["total_alert_episodes"], int(fast.episodes))
                np.testing.assert_equal(row["false_alert_episodes"], int(fast.outside_episodes))
                for index, event in zip(("first", "second"), timing):
                    np.testing.assert_allclose(event["event_recall"], fast[f"{index}_coverage"])
                    delay = event["delay_seconds"]
                    np.testing.assert_equal(np.inf if delay is None else delay, float(fast[f"{index}_delay_s"]))
                if name in ("V1", "V2"):
                    model = NAMES["combined" if name == "V1" else "combined_v2"]
                    source = published[(published.model == model) & (published.split == split)].iloc[0]
                    for k, value in row.items():
                        np.testing.assert_allclose(value, source[k], rtol=1e-10)
                summaries.append(dict(rule=name, split=split, **row, macro_coverage=fast.macro_coverage))
                events.extend(dict(rule=name, split=split, **event) for event in timing)
            v2, v3 = e.score(V2) > 1, e.score(lookup["V3"]) > 1
            if np.any(v2 & ~v3) or np.any(v3 & ~e.agreed):
                raise AssertionError("Expected V2 subset V3 subset V1")
            inside = f.reported_failure_reference.to_numpy(bool)
            for month, mask in [("outside", ~inside), *[(m, inside & (f.timestamp.dt.month == m).to_numpy())
                                                        for m in sorted(f.timestamp[inside].dt.month.unique())]]:
                blocked = mask & e.agreed & ~v2
                audit.append(dict(split=split, month_or_outside=month, v1=int((mask & e.agreed).sum()),
                                  removed_v2=int(blocked.sum()), restored_v3=int((blocked & v3).sum()),
                                  median_if=np.median(e.forest[blocked]) if blocked.any() else None,
                                  median_share=np.median(e.median_share(30)[blocked]) if blocked.any() else None,
                                  median_oil_c=np.median(e.raw_temperature[blocked]) if blocked.any() else None))
            del f, e
    ranked = shortlist(*grids)
    print("Exploratory shortlist:", len(ranked), "rules. First:", ranked.iloc[0].rule)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, frame in [("training_limits", limits), ("experiments", pd.concat(grids)),
                            ("comparison", pd.DataFrame(summaries)), ("events", pd.DataFrame(events)),
                            ("filter_audit", pd.DataFrame(audit)), ("shortlist", ranked),
                            ("sensitivity", pd.concat(sensitivity))]:
        frame.to_csv(args.out / f"{filename}.csv", index=False)
    print(f"Checked {len(grids[0])} policies per split. Results in {args.out}")


if __name__ == "__main__":
    main()
