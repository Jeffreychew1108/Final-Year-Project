"""End-to-end Streamlit checks with actual prepared historical artifacts."""
from pathlib import Path
from datetime import date,time
import unittest
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1] / 'dashboard'


class DashboardAppTests(unittest.TestCase):
    def app(self):
        self.assertTrue((ROOT/'app.py').exists(),'Dashboard entry point has not been implemented')
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        return at

    def test_default_monitor_displays_real_data_and_frozen_combined_detector(self):
        at=self.app()
        self.assertNotIn('model',[w.key for w in at.selectbox])
        self.assertTrue(any('Combined IF + DAE · V3' in x.value for x in at.caption))
        self.assertEqual(at.selectbox(key='split').value,'test')
        self.assertEqual(len([b for b in at.button if (b.key or '').startswith('card_')]), 4)
        self.assertGreater(len(at.get('plotly_chart')),1)

    def test_two_pages_keep_combined_detector_despite_legacy_session_choice(self):
        at=self.app()
        self.assertEqual(at.radio(key='view').options,['Monitor','Alert investigation'])
        at.radio(key='view').set_value('Alert investigation').run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertEqual({m.label:m.value for m in at.metric}['Flagged readings'], '17,273')
        at.radio(key='view').set_value('Monitor').run()
        for old_choice in ['dae','if','fixed']:
            at.session_state['model']=old_choice
            at.run()
            self.assertEqual(len(at.exception),0,str(at.exception))
            self.assertIn('75.10 °C', at.button(key='card_Oil_temperature').label)
            self.assertNotIn('model',[w.key for w in at.selectbox])

    def test_validation_and_july_reference_case(self):
        at=self.app()
        at.selectbox(key='preset_test').select('July fault').run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertIn('2020-07-15',' '.join(x.value for x in at.caption))
        at.selectbox(key='split').select('validation').run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertEqual(len([b for b in at.button if (b.key or '').startswith('card_')]), 4)

    def test_sensor_cards_follow_episode_and_reset_when_period_changes(self):
        at = self.app()
        at.selectbox(key='monitor_episode').select(3).run()
        at.button(key='card_Oil_temperature').click().run()
        self.assertIn('39.62 °C', at.button(key='card_Oil_temperature').label)
        self.assertEqual(at.multiselect(key='sensors').value, ['Oil_temperature'])
        self.assertTrue(any('06 Jun 2020 19:42:19' in x.value for x in at.caption))
        at.selectbox(key='preset_test').select('July fault').run()
        self.assertEqual(at.selectbox(key='monitor_episode').value, 'all')
        self.assertFalse(at.exception)

    def test_historical_alert_precision_uses_the_record_period_on_each_view(self):
        at = self.app()
        at.selectbox(key='preset_test').select('July fault').run()
        test_result = ('Historical alert precision · 96.35%',
                       '18,858 of 19,572 flagged readings')
        test_summary = [c.value for c in at.caption if test_result[0] in c.value]
        self.assertEqual(len(test_summary), 1)
        self.assertIn(test_result[1], test_summary[0])
        self.assertEqual({widget.key for widget in at.selectbox},
                         {'monitor_episode', 'dashboard_design', 'split', 'preset_test'})
        self.assertIn('Avg ·', at.button(key='card_Motor_current').label)
        at.radio(key='view').set_value('Alert investigation').run()
        self.assertIn(test_summary[0], [c.value for c in at.caption])
        evidence = next(d.value for d in at.dataframe if 'State average' in d.value.columns)
        self.assertTrue(evidence['State average'].notna().all())
        self.assertIn('At alert', evidence.columns)
        at.radio(key='view').set_value('Monitor').run()
        at.selectbox(key='dashboard_design').select('Original layout').run()
        self.assertIn(test_summary[0], [c.value for c in at.caption])
        at.selectbox(key='split').select('validation').run()
        result = next(c.value for c in at.caption if 'Historical alert precision' in c.value)
        self.assertIn('96.05%', result)
        self.assertIn('10,900 of 11,348 flagged readings', result)
        self.assertFalse(at.exception)

    def test_episode_evidence_points_are_available(self):
        at=self.app()
        at.radio(key='view').set_value('Alert investigation').run()
        for point in ['First alert','Last alert','Peak anomaly score']:
            at.selectbox(key='evidence_point').select(point).run()
            self.assertEqual(len(at.exception),0,str(at.exception))
            self.assertGreater(len(at.get('plotly_chart')),2)

    def test_empty_time_range_and_empty_sensor_selection_are_explained(self):
        at=self.app()
        at.multiselect(key='sensors').set_value([]).run()
        self.assertFalse(at.exception)
        self.assertIn('Select a sensor in Chart options', ' '.join(p.proto.spec for p in at.get('plotly_chart')))
        at.selectbox(key='preset_test').select('Custom dates').run()
        at.date_input(key='dates_test').set_value((date(2020,6,1),date(2020,6,1)))
        at.time_input(key='to_test').set_value(time(0,1)).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertTrue(any('no observations' in x.value for x in at.info))


if __name__=='__main__':unittest.main()
