"""Historical investigation summaries and a portable, one-page episode record."""
from io import BytesIO

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

MODES = {'combined_v3': 'Combined V3 · Final detector',
         'combined_v2': 'Combined V2 · Filtered investigation',
         'combined': 'Combined V1 · Detection sensitive'}


def duration(seconds):
    seconds = int(seconds)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return (f'{hours} h ' if hours else '') + f'{minutes} min {seconds:02d} s'


def gaps(frame):
    """Return only observed inter-reading breaks. Do not infer missing samples at the edges."""
    delta = frame.timestamp.diff().dt.total_seconds()
    return pd.DataFrame({'Last reading': frame.timestamp.shift(), 'Next reading': frame.timestamp,
                         'Interval (s)': delta}).loc[delta.gt(20)]


def alert_reason(row):
    """Describe the active condition for a flagged V3 reading."""
    if row.combined_v3_override:
        return 'Sustained agreement and high oil temperature'
    if row.if_score >= 1.12:
        return 'Both models agree and IF reached the 1.12 priority threshold'
    return 'Both models agree and oil error share is at most 40%'


def episode_export(exact, model):
    columns = ['timestamp', 'split', 'segment_id', 'operating_cycle_id', 'COMP',
               f'{model}_episode_id', f'{model}_score', f'{model}_alert', 'if_score', 'dae_score']
    if model in ('combined_v2', 'combined_v3'):
        columns.append('combined_v2_oil_share')
    if model == 'combined_v3':
        columns.extend(['combined_v3_agreement_s', 'combined_v3_peak_c', 'combined_v3_override'])
    from dashboard_data import SENSORS
    return exact[columns + list(SENSORS) + ['dae_error_' + s for s in SENSORS]].to_csv(index=False).encode()


def report_pdf(exact, model, row, evidence, choice):
    """Create a local PDF from the same observation used by the evidence panel."""
    page = Image.new('RGB', (1240, 1754), 'white')
    draw = ImageDraw.Draw(page)
    def label(x, y, text, size=26, color='#162e44'):
        draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=color)
    blue = '#1558ad'
    label(84, 78, 'METROPT-3    /    MAINTENANCE REVIEW', 28, blue)
    label(84, 145, f'Alert episode {int(row[model + "_episode_id"])}', 55)
    label(84, 229, MODES[model] + '   /   ' + row.split, 29)
    start, end = exact.timestamp.iloc[0], exact.timestamp.iloc[-1]
    label(84, 315, f'{start}   to   {end}')
    label(84, 364, f'{len(exact):,} flagged readings   /   {duration((end-start).total_seconds())}')
    label(84, 460, choice + '   /   ' + str(row.timestamp), 32, blue)
    label(84, 520, f'Recorded cycle {int(row.operating_cycle_id)}   /   Segment {int(row.segment_id)}   /   COMP {row.COMP:g}')
    label(84, 570, f'Combined ratio {row[model + "_score"]:.5f}    IF {row.if_score:.4f}    Effective DAE {row.dae_score/1.02:.4f}')
    if model in ('combined_v2', 'combined_v3'):
        label(84, 620, f'Oil error share, 30-minute median: {row.combined_v2_oil_share:.1%}' if pd.notna(row.combined_v2_oil_share) else 'Oil error share unavailable')
    if model == 'combined_v3':
        label(84, 660, 'Alert reason: ' + alert_reason(row), 23, blue)
        label(84, 700, f'Agreement: {duration(row.combined_v3_agreement_s)}    '
              f'Oil peak in the last 60 min of agreement: {row.combined_v3_peak_c:.2f} °C', 23)
    def table_line(y, cells, color):
        for x, cell in zip([84, 435, 568, 765, 966], cells):
            label(x, y, cell, 25, color)
    table_line(750, ['Sensor', 'Unit', 'At alert', 'State mean', 'Error share'], blue)
    for i, r in enumerate(evidence.to_dict('records')):
        y = 809 + i * 77
        draw.line((84, y-15, 1156, y-15), fill='#ccdae7', width=2)
        avg = r['State average']
        table_line(y, [r['sensor'], r['Unit'], f"{r['At alert']:.4f}",
                       f'{avg:.4f}' if pd.notna(avg) else 'N/A', f"{r['reconstruction_share']:.2f}%"], '#162e44')
    label(84, 1420, 'State mean uses February-March readings with the same intake-valve state.', 25)
    label(84, 1470, 'Error shares refer to the selected timestamp only.', 25)
    label(84, 1560, 'Historical replay. Confirm the cause separately before drawing conclusions.', 25, blue)
    out = BytesIO()
    page.save(out, format='PDF', resolution=150, quality=94)
    return out.getvalue()
