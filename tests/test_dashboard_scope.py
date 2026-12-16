"""Old sessions should recover when a dashboard page is retired."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class ScopeTests(unittest.TestCase):
    def test_retired_view_opens_monitor(self):
        app = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'
        at = AppTest.from_file(str(app), default_timeout=45)
        at.session_state['view'] = 'Data quality'
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.radio(key='view').value, 'Monitor')
        self.assertEqual(at.radio(key='view').options, ['Monitor', 'Alert investigation'])


if __name__ == '__main__':
    unittest.main()
