"""Regression checks for fixed detector views and exporting historical evidence."""
from io import BytesIO
from pathlib import Path
import sys
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parents[1] / 'dashboard'
sys.path.insert(0, str(HERE))
import dashboard_data as data
from review import gaps, duration, episode_export, report_pdf


class ReviewTests(unittest.TestCase):
    def july(self):
        at = AppTest.from_file(str(HERE/'app.py'), default_timeout=45).run()
        at.selectbox(key='preset_test').select('July fault').run()
        self.assertFalse(at.exception)
        return at

    def test_fixed_detector_in_both_views(self):
        at = self.july()
        self.assertNotIn('review_mode', [box.key for box in at.selectbox])
        at.radio(key='view').set_value('Alert investigation').run()
        self.assertNotIn('review_mode', [box.key for box in at.selectbox])
        self.assertEqual(at.selectbox(key='episode_test_combined_v3').value, 6)
        self.assertEqual({m.label:m.value for m in at.metric}['Flagged readings'], '1,637')
        self.assertFalse(at.exception)

    def test_july_investigation(self):
        at = self.july()
        at.radio(key='view').set_value('Alert investigation').run()
        at.selectbox(key='episode_test_combined_v3').select(10).run()
        at.selectbox(key='evidence_point').select('First alert').run()
        m = {v.label:v.value for v in at.metric}
        self.assertEqual(m['Episode span'], '1 h 29 min 14 s')
        self.assertEqual(m['IF / IF cutoff'], '1.1254')
        self.assertEqual(m['Oil temperature error share · 30 min'], '89.3%')
        self.assertIn('cycle 13360', ' '.join(x.value for x in at.caption))
        at.selectbox(key='compare_sensor').select('TP2').run()
        self.assertIn('6.424 bar',' '.join(x.proto.spec for x in at.get('plotly_chart')))
        self.assertFalse(at.exception)

    def test_july_v3_override_from_monitor(self):
        at = self.july()
        at.selectbox(key="monitor_episode").select(9).run()
        next(b for b in at.button if b.label == "Investigate alert #9").click().run()
        self.assertEqual(at.selectbox(key="episode_test_combined_v3").value, 9)
        at.selectbox(key="evidence_point").select("First alert").run()
        self.assertFalse(at.exception)
        self.assertIn("Sustained agreement", " ".join(x.value for x in at.markdown))
        captions = " ".join(x.value for x in at.caption)
        self.assertIn("2020-07-15 14:29:41", captions)
        self.assertIn("1 min 30 s", captions)
        tables = [t.value for t in at.table if "Readings flagged" in t.value]
        self.assertEqual(tables[0]["Readings flagged"].iloc[1], "1,585 / 1,622 (97.72%)")
        self.assertEqual(tables[0]["Delay to first alert"].iloc[1], "00:00:00")

    def test_gap_boundary(self):
        frame = pd.DataFrame({'timestamp':pd.to_datetime([0,20,41], unit='s')})
        self.assertEqual(gaps(frame)['Interval (s)'].tolist(), [21])
        self.assertEqual(duration(3600), '1 h 0 min 00 s')

    def test_csv_and_pdf_in_both_modes(self):
        f = data.query_records('test','2020-07-15','2020-07-16')
        self.assertEqual(gaps(f)['Interval (s)'].max(),425)
        for model, episode in [('combined',15),('combined_v2',6),('combined_v3',9)]:
            rows = f[f[model+'_episode_id'].eq(episode)]
            csv = pd.read_csv(BytesIO(episode_export(rows,model)))
            self.assertTrue(csv[model+'_alert'].all())
            self.assertEqual(len(csv), 13 if episode == 6 else len(rows))
            self.assertEqual('combined_v2_oil_share' in csv, model != 'combined')
            if model == 'combined_v3':
                self.assertEqual(len(csv), 1046)
                self.assertTrue(csv.combined_v3_override.all())
                self.assertEqual(csv.combined_v3_agreement_s.iloc[0], 90.)
                self.assertAlmostEqual(csv.combined_v3_peak_c.iloc[0], 81.575)
            row = rows.iloc[0]
            evidence = data.sensor_evidence(row,model).rename(columns={'value':'At alert'})
            evidence['State average'] = float('nan')
            evidence['Unit'] = 'bar'
            pdf = report_pdf(rows,model,row,evidence,'First alert')
            self.assertTrue(pdf.startswith(b'%PDF-') and pdf.rstrip().endswith(b'%%EOF'))

    def test_validation_fixed_detector(self):
        at = self.july()
        at.selectbox(key='split').select('validation').run()
        self.assertTrue(any('Historical alert precision · 96.05%' in c.value for c in at.caption))
        self.assertFalse(at.exception)
