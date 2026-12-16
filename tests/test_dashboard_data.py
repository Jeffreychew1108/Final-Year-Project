"""Behavior checks for historical queries and frozen-source reconciliation."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dashboard'))
try:
    import dashboard_data as data
    import prepare_dashboard as prepare
except ImportError:
    data = prepare = None


class HistoricalQueries(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(data, "dashboard data implementation is required")
        self.assertIsNotNone(prepare, "dashboard preparation implementation is required")
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.db = Path(self.folder.name) / "cache.sqlite"
        # Continuous alarms cross a >20s gap and a segment boundary. A later
        # reference-positive row makes episode1 mixed even when it is clipped.
        self.frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:10",
                "2020-01-01 00:00:40", "2020-01-01 00:00:50", "2020-01-01 00:01:00",
                "2020-01-01 00:01:10"]),
            "split": ["test"] * 6, "segment_id": [1, 1, 1, 2, 2, 2],
            "operating_cycle_id": [1, 1, 1, 2, 2, 2], "COMP": [0.] * 6,
            "reported_failure_reference": [False, True, False, False, False, True],
            **{sensor: [float(i + 1)] * 6 for i, sensor in enumerate(data.SENSORS)},
        })
        self.pred = {}
        for model in ("fixed", "if", "dae", "combined"):
            p = self.frame[["timestamp", "split", "segment_id", "reported_failure_reference"]].copy()
            p["anomaly_score"] = [2., 3., 4., 5., .5, 2.]
            p["is_anomaly"] = [True, True, True, True, False, True]
            self.pred[model] = p
        cutoffs = {"IF": 1., "DAE": 1., "fixed": 1.}
        # Exact combined score follows frozen component scores, not the saved
        # supporting ratio, and must never be recalculated from clipped history.
        self.records, self.episodes = prepare.assemble_records(
            self.frame, self.pred, np.ones((6, 7), dtype=np.float32), cutoffs)
        self.manifest = {"schema_version": 1, "scaler": {"mean": [0.] * 7, "scale": [1.] * 7},
                         "source_sha256": {}}
        prepare.write_cache({"test": (self.records, self.episodes)}, self.manifest, self.db)

    def test_inclusive_query_keeps_saved_scores_and_stable_episode_ids(self):
        query = data.query_records("test", "2020-01-01 00:00:10", "2020-01-01 00:00:50", self.db)
        self.assertEqual(query.timestamp.dt.second.tolist(), [10, 40, 50])
        self.assertEqual(query.if_episode_id.tolist(), [1, 2, 3])
        self.assertEqual(query.if_score.tolist(), [3., 4., 5.])
        self.assertEqual(query.if_alert.tolist(), [True, True, True])
        self.assertEqual(query.absolute_z_TP2.tolist(), [1., 1., 1.])
        self.assertEqual(data.bounds("test", self.db),
            (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01 00:01:10")))

    def test_gap_segment_and_unflagged_row_reset_episodes(self):
        query = data.query_records("test", *data.bounds("test", self.db), self.db)
        self.assertEqual(query.if_episode_id.tolist(), [1, 1, 2, 3, 0, 4])
        metrics = data.summary(query, "if")
        self.assertEqual({k: metrics[k] for k in ["rows", "tp", "fp", "fn", "tn", "total_episodes", "pure_outside_episodes"]},
            {"rows": 6, "tp": 2, "fp": 3, "fn": 0, "tn": 1, "total_episodes": 4, "pure_outside_episodes": 2})
        self.assertEqual(metrics["precision"], .4)

    def test_clipped_episode_keeps_full_boundaries_and_full_reference_status(self):
        query = data.query_records("test", "2020-01-01", "2020-01-01", self.db)
        self.assertEqual(data.summary(query, "if")["pure_outside_episodes"], 0)
        episodes = data.query_episodes("test", "if", "2020-01-01", "2020-01-01", self.db)
        self.assertEqual(episodes.episode_id.tolist(), [1])
        self.assertEqual(episodes.iloc[0]["end"], pd.Timestamp("2020-01-01 00:00:10"))
        self.assertEqual(int(episodes.iloc[0].reference_rows), 1)
        self.assertFalse(bool(episodes.iloc[0].pure_outside))

    def test_empty_ranges_and_invalid_names_do_not_mutate_cache(self):
        before = self.db.read_bytes()
        query = data.query_records("test", "2021-01-01", "2021-01-02", self.db)
        self.assertEqual(data.summary(query, "combined")["rows"], 0)
        self.assertEqual(data.summary(query, "combined")["precision"], 0.)
        self.assertTrue(data.query_records("test", "2020-01-02", "2020-01-01", self.db).empty)
        with self.assertRaises(ValueError):
            data.query_records("train", "2020-01-01", "2020-01-02", self.db)
        with self.assertRaises(ValueError):
            data.query_episodes("test", "bad_model", "2020-01-01", "2020-01-02", self.db)
        self.assertEqual(self.db.read_bytes(), before)

    def test_missing_cache_is_helpful_and_not_created(self):
        missing = self.db.with_name("missing.sqlite")
        with self.assertRaisesRegex(FileNotFoundError, "prepare_dashboard"):
            data.load_manifest(missing)
        self.assertFalse(missing.exists())

    def test_sensor_evidence_is_pointwise_with_percentage_shares(self):
        row = data.query_records("test", "2020-01-01", "2020-01-01", self.db).iloc[0]
        evidence = data.sensor_evidence(row, "combined")
        self.assertEqual(set(evidence.sensor), set(data.SENSORS))
        self.assertAlmostEqual(evidence.reconstruction_share.sum(), 100.)
        self.assertEqual(evidence.reconstruction_error.tolist(), [1.] * 7)
        self.assertIn("causal", evidence.attrs["caveat"])

    def test_alignment_rejects_changed_reference_and_nonfinite_residuals(self):
        bad = {k: v.copy() for k, v in self.pred.items()}
        bad["if"].loc[0, "reported_failure_reference"] = True
        with self.assertRaises(ValueError):
            prepare.assemble_records(self.frame, bad, np.ones((6, 7), dtype=np.float32), {"IF": 1., "DAE": 1., "fixed": 1.})
        errors = np.ones((6, 7), dtype=np.float32); errors[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prepare.assemble_records(self.frame, self.pred, errors, {"IF": 1., "DAE": 1., "fixed": 1.})

    def test_original_cycle_ids_survive_detector_specific_cycle_numbering(self):
        internal = {k: v.copy() for k, v in self.pred.items()}
        internal["if"]["operating_cycle_id"] = [99] * 6
        records, _ = prepare.assemble_records(self.frame, internal,
            np.ones((6, 7), dtype=np.float32), {"IF": 1., "DAE": 1., "fixed": 1.})
        self.assertEqual(records.operating_cycle_id.tolist(), [1, 1, 1, 2, 2, 2])

    def test_v3_uses_elapsed_seconds_and_history_before_selection(self):
        self.frame["timestamp"] = pd.date_range("2020-01-01", periods=6, freq="15s")
        self.frame["segment_id"] = 1
        self.frame["Oil_temperature"] = [82, 79, 79, 79, 79, 79]
        for model, pred in self.pred.items():
            pred["timestamp"] = self.frame.timestamp
            pred["segment_id"] = 1
            pred["is_anomaly"] = True
            pred["anomaly_score"] = 1.05
        errors = np.zeros((6, 7))
        errors[:, data.SENSORS.index("Oil_temperature")] = 1.
        records, episodes = prepare.assemble_records(self.frame, self.pred, errors,
                                                      {"IF": 1., "DAE": 1., "fixed": 1.})
        self.assertFalse(records.combined_v2_alert.any())
        self.assertEqual(records.combined_v3_alert.tolist(), [False] * 4 + [True, True])
        prepare.write_cache({"test": (records, episodes)}, self.manifest, self.db)
        row = data.query_records("test", "2020-01-01 00:01", "2020-01-01 00:01", self.db).iloc[0]
        self.assertTrue(row.combined_v3_override)
        self.assertEqual(row.combined_v3_peak_c, 82.)
        self.assertEqual(row.combined_v3_agreement_s, 60.)

    def test_average_precision_keeps_score_ties_in_one_threshold_group(self):
        # Tied top scores: precision1/2 at recall1/2, then precision2/3
        # at recall1. Expected AP is 1/4+1/3; Boolean-flag AP differs.
        self.assertAlmostEqual(prepare.average_precision(
            [True, False, True, False], [2., 2., 1., 0.]), 7. / 12.)


class FrozenCacheIntegration(unittest.TestCase):
    @unittest.skipUnless(data is not None and data.DEFAULT_DB.exists(), "actual cache not built yet")
    def test_actual_cache_matches_all_saved_models(self):
        receipt = prepare.verify_cache(data.DEFAULT_DB, verify_sources=True)
        self.assertEqual(receipt["rows"], 954384)
        self.assertEqual(receipt["model_split_checks"], 12)
        frame = data.query_records("test", "2020-06-05 10:00:00", "2020-06-05 10:00:30")
        self.assertTrue((frame.dae_alert == (frame.dae_score > 1)).all())



if __name__ == "__main__":
    unittest.main()
