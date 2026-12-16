"""Chart contracts: filter bounds and honest breaks after display sampling."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'dashboard'))
import app


class PlotTests(unittest.TestCase):
    def test_sampling_keeps_alarm_transitions_and_original_gap_boundaries(self):
        seconds=np.r_[np.arange(50)*10,np.arange(50)*10+1500]
        f=pd.DataFrame(dict(timestamp=pd.to_datetime(seconds,unit='s'),segment_id=[1]*50+[2]*50,
                            combined_alert=np.arange(100)==33,combined_score=np.ones(100)))
        sampled=app.sample_plot(f,'combined',limit=8)
        self.assertTrue({0,32,33,34,49,50,99}.issubset(sampled.index))
        x,y=app.line_values(sampled,'combined_score')
        self.assertEqual(x.count(None),1)

    def test_score_chart_keeps_review_range_when_full_episode_extends_outside_it(self):
        f=pd.DataFrame(dict(timestamp=pd.date_range('2020-06-05',periods=3,freq='10s'),
                            segment_id=[1]*3,combined_alert=[True]*3,combined_score=[1.1,1.2,1.3]))
        ep=pd.DataFrame(dict(start=[pd.Timestamp('2020-06-04')],end=[pd.Timestamp('2020-06-07')]))
        fig=app.score_chart(f,'combined',ep)
        self.assertEqual(fig.layout.xaxis.range,(f.timestamp.iloc[0],f.timestamp.iloc[-1]))
        shaded=[s for s in fig.layout.shapes if s.type=='rect']
        self.assertEqual((shaded[0].x0,shaded[0].x1),(f.timestamp.iloc[0],f.timestamp.iloc[-1]))

    def test_sensor_legend_lists_each_line_and_groups_shared_overlays(self):
        frame = pd.DataFrame(dict(
            timestamp=pd.date_range('2020-06-05', periods=2, freq='10s'),
            segment_id=[1, 1], COMP=[0, 1], combined_alert=[False, True],
            TP2=[1.0, 8.0], TP3=[8.0, 9.0]))
        reference = {'sensor_average': {'0': {'TP2': 0.0, 'TP3': 8.5},
                                        '1': {'TP2': 8.8, 'TP3': 9.0}}}
        figure = app.sensor_chart(frame, 'combined', ['TP2', 'TP3'], reference=reference)
        entries = {trace.name for trace in figure.data if trace.showlegend}
        self.assertEqual(entries, {'Compressor pressure', 'Pneumatic panel pressure',
                                   'Same-state average', 'Flagged reading'})
        for name in ('Same-state average', 'Flagged reading'):
            group = [trace for trace in figure.data if trace.name == name]
            self.assertEqual(len(group), 2)
            self.assertTrue(group[0].legendgroup)
            self.assertEqual(group[0].legendgroup, group[1].legendgroup)
            self.assertEqual(sum(bool(trace.showlegend) for trace in group), 1)

    def test_score_cutoff_has_a_legend_entry_and_a_label_on_the_line(self):
        frame = pd.DataFrame(dict(
            timestamp=pd.date_range('2020-06-05', periods=2, freq='10s'),
            segment_id=[1, 1], combined_alert=[False, False], combined_score=[0.8, 0.9]))
        figure = app.score_chart(frame, 'combined', pd.DataFrame())
        cutoff = figure.layout.shapes[0]
        self.assertTrue(cutoff.showlegend)
        self.assertEqual((cutoff.y0, cutoff.y1), (1, 1))
        self.assertEqual(cutoff.label.text, cutoff.name)


if __name__=='__main__':unittest.main()
