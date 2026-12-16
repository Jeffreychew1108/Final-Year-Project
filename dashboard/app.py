"""Historical MetroPT-3 investigation interface over frozen detector outputs."""
from datetime import datetime,time
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import dashboard_data as data
from review import MODES, alert_reason, duration, gaps, episode_export, report_pdf
from alert_timeline import timeline_control, timeline_data
from equipment_3d import SENSOR_POINTS, equipment_figure, reading_text

WORKSPACE=HERE.parent

COMBINED_MODELS = set(MODES)
V3_SCORE_HELP = (
    'An alert needs IF above 1 and DAE above 1.02. It also needs an IF ratio of at least 1.12, '
    'a 30-minute median oil error share of at most 40%, or 60 seconds of continuous agreement '
    'with oil reaching 81.55 °C in the last hour of the same run.'
)
DB=Path(os.environ.get('METROPT_DASHBOARD_DB',str(data.DEFAULT_DB)))
BLUE = '#1b59f8'
ORANGE = '#c2472b'
INK = '#151e23'
MUTED = '#5f6673'
COLORS = [BLUE, '#147c8a', '#8062b7', '#2a8568', '#a3596f', '#626ec5', '#72798a']
RAIL_SIGNAL = '#72d3c6'
RAIL_ALERT = '#ffa15d'
RAIL_COLORS = [RAIL_SIGNAL, '#91b9ff', '#c5aaff', '#a5d083', '#ecaab8', '#adc0f8', '#b4c0cb']
PAGES = {
    'Monitor': 'Track air compressor alerts and sensor readings.',
    'Alert investigation': 'Inspect an alert episode and the readings behind it.',
}


@st.cache_data(max_entries=4,show_spinner=False)
def records(split,start,end,signature):
    return data.query_records(split,start,end,db=DB)


@st.cache_data(max_entries=8,show_spinner=False)
def episodes(split,model,start,end,signature):
    return data.query_episodes(split,model,start,end,db=DB)


@st.cache_data(show_spinner=False, max_entries=4)
def read_engineering_reference(path, modified):
    payload = json.loads(Path(path).read_text())
    return {"sensor_average": payload.get("sensor_average", {})}


def engineering_reference():
    path = DB.with_name('engineering_reference.json')
    if path.is_file():
        return read_engineering_reference(str(path), path.stat().st_mtime_ns)
    return {}


def same_state_average(row, reference):
    if pd.isna(row.COMP):
        return {}
    return reference.get('sensor_average', {}).get(str(int(row.COMP)), {})


def plot_blocks(frame):
    return (frame.segment_id.ne(frame.segment_id.shift())
            | frame.timestamp.diff().gt(pd.Timedelta(seconds=20))).cumsum()


def sample_plot(frame,model,limit=2600):
    """Display sampling only; preserve observed blocks and alarm transitions."""
    f=frame.copy()
    f['_block']=plot_blocks(f)
    if len(f)<=limit:return f
    changed=f['_block'].ne(f['_block'].shift())|f['_block'].ne(f['_block'].shift(-1))
    changed|=f[f'{model}_alert'].ne(f[f'{model}_alert'].shift())|f[f'{model}_alert'].ne(f[f'{model}_alert'].shift(-1))
    positions=np.unique(np.r_[np.linspace(0,len(f)-1,limit,dtype=int),np.flatnonzero(changed)])
    return f.iloc[positions]


def line_values(frame,column):
    """Insert visible breaks from full-data block IDs, not sample spacing."""
    x=[];y=[];previous=None
    for row in frame[['timestamp','_block',column]].itertuples(index=False,name=None):
        stamp,block,value=row
        if previous is not None and block!=previous:x.append(None);y.append(None)
        x.append(stamp);y.append(value);previous=block
    return x,y


def style_figure(fig,height=300, *, night=False):
    fig.update_layout(template='plotly_dark' if night else 'plotly_white',height=height,margin=dict(l=8,r=16,t=24,b=26),
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, system-ui, sans-serif',color='#bdcbd7' if night else '#435667',size=11),
        hoverlabel=dict(bgcolor='#17222c' if night else '#ffffff',
                        font_color='#eef4f8' if night else INK),
        hovermode='x unified')
    fig.update_xaxes(showgrid=False,zeroline=False,automargin=True)
    fig.update_yaxes(gridcolor='#303e4a' if night else '#d9e2e8',zeroline=False,automargin=True)
    return fig


def score_chart(frame,model,ep,components=False,height=330, *, night=False):
    f=sample_plot(frame,model)
    fig=go.Figure()
    x,y=line_values(f,f'{model}_score')
    alert_color = RAIL_ALERT if night else ORANGE
    fig.add_trace(go.Scatter(x=x,y=y,name='Anomaly score / cutoff',
                             mode='lines+markers' if len(f) == 1 else 'lines',
                             line=dict(color=RAIL_SIGNAL if night else BLUE,width=2)))
    if components and model in COMBINED_MODELS:
        for key,label,color,divisor in [('if','IF component','#8194a8',1),('dae','DAE component / 1.02','#b79a77',1.02)]:
            xx,yy=line_values(f,f'{key}_score')
            fig.add_trace(go.Scatter(x=xx,y=[None if v is None else v/divisor for v in yy],name=label,
                mode='lines',line=dict(color=color,width=1,dash='dot')))
    active=f[f[f'{model}_alert']]
    fig.add_trace(go.Scatter(
        x=active.timestamp if not active.empty else [None],
        y=active[f'{model}_score'] if not active.empty else [None],
        name='Flagged reading', mode='markers', marker=dict(size=4, color=alert_color),
    ))
    fig.add_hline(
        y=1, line_dash='dash', line_color=alert_color, name='Cutoff · 1.0', showlegend=True,
        label=dict(text='Cutoff · 1.0', textposition='end', yanchor='bottom',
                   font=dict(color=alert_color, size=11)),
    )
    for e in ep.head(80).itertuples():
        fig.add_vrect(x0=max(e.start,frame.timestamp.min()),x1=min(e.end,frame.timestamp.max()),
                      fillcolor=alert_color,opacity=.06,line_width=0,layer='below')
    fig.update_yaxes(title='Relative anomaly score')
    fig.update_xaxes(range=[frame.timestamp.min(),frame.timestamp.max()])
    style_figure(fig, height, night=night)
    fig.update_layout(
        margin=dict(b=78 if components else 60),
        legend=dict(orientation='h', yref='container', yanchor='bottom', y=0, x=0),
    )
    return fig


def average_line_points(frame, plotted_index):
    """Keep exact state changes and block boundaries for the stepped average."""
    block = plot_blocks(frame)
    state = frame.COMP
    keep = (frame.index.isin(plotted_index) | state.ne(state.shift())
            | block.ne(block.shift()) | block.ne(block.shift(-1)))
    return frame.loc[keep, ['timestamp', 'COMP']].assign(_block=block.loc[keep])


def sensor_chart(frame,model,sensors,evidence_time=None, *, reference=None, night=False,
                 show_reading_legend=True):
    f=sample_plot(frame,model)
    fig=make_subplots(rows=len(sensors),cols=1,shared_xaxes=True,vertical_spacing=.045,
                      subplot_titles=[s.replace('_',' ') for s in sensors])
    palette = RAIL_COLORS if night else COLORS
    sensor_names = {name: label for name, label, _, _ in SENSOR_POINTS}
    averages = (reference or {}).get('sensor_average', {})
    baseline = average_line_points(frame, f.index) if averages else None
    has_average = False
    active = f[f[f'{model}_alert']]
    flagged_x = active.timestamp if not active.empty else [None]
    for i,sensor in enumerate(sensors,1):
        x,y=line_values(f,sensor)
        fig.add_trace(go.Scatter(x=x,y=y,mode='lines+markers' if len(f) == 1 else 'lines',
                                 name=sensor_names.get(sensor, sensor.replace('_', ' ')),
                                 line=dict(color=palette[i-1], width=1.5),
                                 showlegend=show_reading_legend),row=i,col=1)
        if baseline is not None:
            by_state = {int(state): values[sensor] for state, values in averages.items() if sensor in values}
            baseline['average'] = baseline.COMP.map(by_state)
            if baseline['average'].notna().any():
                avg_x, avg_y = line_values(baseline, 'average')
                fig.add_trace(go.Scatter(
                    x=avg_x, y=avg_y, mode='lines', name='Same-state average',
                    legendgroup='state-average', legendrank=1001,
                    showlegend=not has_average, connectgaps=False,
                    line=dict(color='#b8c7d5' if night else '#52667a', dash='dash', shape='hv', width=1.5),
                    hovertemplate='Same-state average: %{y:.2f}<extra></extra>',
                ),row=i,col=1)
                has_average = True
        fig.add_trace(go.Scatter(
            x=flagged_x, y=active[sensor] if not active.empty else [None],
            mode='markers', name='Flagged reading', legendgroup='flagged-readings', legendrank=1002,
            marker=dict(color=RAIL_ALERT if night else ORANGE, size=3),
            showlegend=show_reading_legend and i == 1,
        ), row=i, col=1)
    if evidence_time is not None:fig.add_vline(x=pd.Timestamp(evidence_time),line_dash='dot',line_color='#e2ebf2' if night else INK)
    style_figure(fig,max(300,180*len(sensors)), night=night)
    if show_reading_legend or has_average:
        fig.update_layout(margin=dict(b=52),
                          legend=dict(orientation='h', yref='container', yanchor='bottom', y=0, x=0,
                                      groupclick='togglegroup'))
    return fig


def show_kpis(frame,model):
    values = data.summary(frame, model)
    latest_alert = frame.loc[frame[f'{model}_alert'], 'timestamp'].max()
    metrics = [
        ('episodes', 'Alert episodes', f'{values["total_episodes"]:,}'),
        ('latest', 'Latest alert in period', latest_alert.strftime('%b %d, %H:%M') if pd.notna(latest_alert) else 'None'),
        ('readings', 'Observed readings', f'{values["rows"]:,}'),
        ('alerts', 'Flagged readings', f'{values["alert_rows"]:,}'),
    ]
    with st.container(key='kpi_grid'):
        st.subheader('Interval overview')
        for offset in (0, 2):
            for column, (key, label, value) in zip(st.columns(2), metrics[offset:offset+2]):
                with column, st.container(key=f'kpi_{key}', border=True):
                    st.metric(label, value)
        st.caption('Consecutive flagged readings form an alert episode. A break in the data can split an episode.')


def episode_table(ep):
    if ep.empty:st.info('There are no alert episodes in this interval.');return
    display=ep[['episode_id','start','end','alert_rows','span_seconds','peak_score']].copy()
    display=display.rename(columns={'episode_id':'Episode','start':'Start','end':'End','alert_rows':'Readings',
        'span_seconds':'Span (s)','peak_score':'Peak ratio'})
    st.dataframe(display,hide_index=True,width='stretch')
    st.download_button('Download alert periods',ep.to_csv(index=False).encode(),file_name='metropt_alert_periods.csv',mime='text/csv')


def monitor_score(frame, ep, model, *, night):
    st.subheader('Anomaly score')
    components = st.checkbox('Show component scores', value=False, key='components')
    st.plotly_chart(score_chart(frame, model, ep, components,
                                height=270, night=night),
                    width='stretch', key='monitor_score', theme=None)
    st.caption('The cutoff is 1. Orange marks flagged readings. Gaps in the readings break the line.')
    if len(ep)>80:st.caption('The first 80 alert periods are shaded; every period is available in the table below.')


def select_sensor(sensor):
    st.session_state['focus_sensor'] = sensor
    st.session_state['sensors'] = [sensor]


def select_timeline_interval(key, valid_intervals):
    interval = st.session_state[key].get('picked')
    if interval in valid_intervals:
        st.session_state['monitor_episode'] = interval


def open_episode(split, model, episode_id):
    st.session_state['view'] = 'Alert investigation'
    st.session_state[f'episode_{split}_{model}'] = episode_id


def inspect_equipment(frame, row, sensor, model, reference, night):
    labels = {name: f'{label} ({unit})' for name, label, unit, _ in SENSOR_POINTS}
    with st.container(key='inspection_charts'):
        schematic, detail = st.columns(2)
        with schematic:
            st.subheader('Equipment schematic', help='Schematic sensor positions. Drag to rotate or hover for readings.')
            figure = equipment_figure(row, sensor)
            selection_color = '#92bfff' if night else '#2458b8'
            figure.update_traces(selector=dict(type='scatter3d'),
                                 textfont_color='#eef4f8' if night else INK,
                                 marker_color=[selection_color if name == sensor else '#719099' for name in labels])
            figure.update_traces(selector=dict(type='scatter3d'), mode='markers')
            position = next(point for name, _, _, point in SENSOR_POINTS if name == sensor)
            figure.update_layout(scene_annotations=[dict(
                x=position[0], y=position[1], z=position[2], text=labels[sensor],
                showarrow=True, ax=0, ay=-30, arrowcolor=selection_color, bordercolor=selection_color,
                bgcolor='#17222c' if night else 'white', font=dict(color=selection_color, size=11))])
            figure.update_layout(height=200, font=dict(family='Inter, system-ui, sans-serif'),
                                 scene_camera_eye=dict(x=.77, y=-1.5, z=.93))
            st.plotly_chart(figure, theme=None, width='stretch', key='equipment_3d')
        with detail:
            st.subheader(labels[sensor], help='Available readings within 15 minutes of the selected observation. The dotted line marks that observation.')
            window = frame.loc[frame.timestamp.between(row.timestamp - pd.Timedelta(minutes=15),
                                                       row.timestamp + pd.Timedelta(minutes=15))]
            figure = sensor_chart(window, model, [sensor], row.timestamp,
                                  reference=reference, night=night, show_reading_legend=False)
            figure.layout.annotations = ()
            figure.update_layout(height=200, margin=dict(l=6,r=8,t=8))
            st.plotly_chart(figure, width='stretch', theme=None, key='equipment_sensor_trend')


def linked_charts(frame, episodes, model, start, end, reference, night):
    with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
        st.caption(f'{start:%d %b %Y %H:%M:%S} → {end:%d %b %Y %H:%M:%S}')
        with st.popover('Chart options'):
            sensors = st.multiselect('Sensors', data.SENSORS, key='sensors')
            components = st.checkbox('Show component scores', key='components')
    labels = {name: f'{label} ({unit})' for name, label, unit, _ in SENSOR_POINTS}
    with st.container(key='period_charts'):
        left, right = st.columns(2)
        trend_card = left.container(key='readings_panel', height='stretch')
        with trend_card:
            st.subheader('Sensor trends', help='Click a legend item to show or hide it. The dashed line is the February–March average for the same intake-valve state. Orange points mark flagged readings. Gaps indicate missing observations.')
            if sensors:
                trend = sensor_chart(frame, model, sensors, reference=reference, night=night)
                for annotation, name in zip(trend.layout.annotations, sensors):
                    annotation.text = labels.get(name, name)
                    annotation.font.size = 12
            else:
                trend = style_figure(go.Figure(), night=night)
                trend.add_annotation(text='Select a sensor in Chart options', x=.5, y=.5,
                                     xref='paper', yref='paper', showarrow=False)
                trend.update_yaxes(visible=False)
        score_card = right.container(key='score_panel', height='stretch')
        with score_card:
            help_text = V3_SCORE_HELP if model == 'combined_v3' else 'A score above 1 marks an alert.'
            st.subheader('Anomaly score', help=help_text)
            score = score_chart(frame, model, episodes, components, night=night)
        limits = [start, end] if end > start else [start-pd.Timedelta(seconds=5), end+pd.Timedelta(seconds=5)]
        if len(sensors) > 3:
            bottom = 136
        elif components or len(sensors) > 1:
            bottom = 96
        else:
            bottom = 72
        for panel, fig, key in [(trend_card, trend, 'monitor_sensors'), (score_card, score, 'monitor_score')]:
            fig.update_layout(height=max(245, 150 * len(sensors)) + bottom - 64, margin=dict(l=48,r=18,t=26,b=bottom))
            fig.update_xaxes(range=limits, automargin=False, nticks=4)
            fig.update_yaxes(automargin=False)
            panel.plotly_chart(fig, width='stretch', key=key, theme=None)


def model_performance(split, model):
    """Show the published evaluation for the full record period."""
    period, dates = {'test': ('Replay', 'Jun–Sep 2020'),
                     'validation': ('Validation', 'Apr–May 2020')}[split]
    model_name = data.MODEL_LABELS[model]
    results_dir = WORKSPACE / 'results/final_comparison'
    try:
        comparison = pd.read_csv(results_dir / 'model_comparison.csv')
        timing = pd.read_csv(results_dir / 'detection_timing.csv')
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        with st.expander('Model performance'):
            st.caption('Published evaluation results are unavailable.')
        return

    matches = comparison.loc[comparison.model.eq(model_name) & comparison.split.eq(split)]
    if matches.empty:
        with st.expander('Model performance'):
            st.caption('Published evaluation results are unavailable for this period.')
        return
    result = matches.iloc[0]
    flagged = int(result.tp) + int(result.fp)
    st.caption(
        f'**Historical alert precision · {result.precision:.2%}** · '
        f'{int(result.tp):,} of {flagged:,} flagged readings fell inside reported fault windows '
        f'during the full {period.lower()} period ({dates}).'
    )
    events = timing.loc[timing.model.eq(model_name) & timing.split.eq(split)].sort_values('start')
    with st.expander('Model performance'):
        st.caption(f'{MODES[model]} · Full {period.lower()} period ({dates}), evaluated against reported fault windows.')
        columns = st.columns(4)
        for column, (label, key) in zip(columns, (
            ('Precision', 'precision'), ('Recall', 'recall'), ('F1', 'f1'),
            ('Average precision', 'average_precision_AP'),
        )):
            column.metric(label, f'{result[key]:.2%}')
        st.caption(f'{int(result.events_detected)}/{len(events)} reported faults detected · '
                   f'{int(result.false_alert_episodes)} of {int(result.total_alert_episodes)} '
                   'alert episodes entirely outside reported fault windows.')
        if not events.empty:
            delays = events.delay_seconds.map(
                lambda seconds: 'No alert' if pd.isna(seconds)
                else str(pd.Timedelta(seconds=int(seconds))).removeprefix('0 days ')
            )
            st.table(pd.DataFrame({
                'Reported fault': pd.to_datetime(events.start).dt.strftime('%d %b %Y').to_list(),
                'Delay to first alert': delays.to_list(),
                'Readings flagged': [f'{r.flagged_rows:,} / {r.reference_rows:,} ({r.event_recall:.2%})' for r in events.itertuples()],
            }), hide_index=True)


        st.caption('V3 was refined using these historical events. Precision describes flagged readings across the full period, not the probability of a fault at this reading.')
        rows = []
        for key, name in MODES.items():
            label = data.MODEL_LABELS[key]
            entry = comparison.loc[comparison.model.eq(label) & comparison.split.eq(split)]
            if entry.empty:
                continue
            entry = entry.iloc[0]
            rows.append({'Mode':name.split(' ·')[0], 'Precision':f'{entry.precision:.2%}',
                         'Recall':f'{entry.recall:.2%}', 'F1':f'{entry.f1:.2%}',
                         'AP':f'{entry.average_precision_AP:.4f}', 'Outside-only episodes':int(entry.false_alert_episodes)})
        st.table(pd.DataFrame(rows), hide_index=True)


def maintenance_monitor(frame, ep, model, split, start, end, *, night=False):
    scope = (split, model, start, end)
    timeline = timeline_data(frame, model, start, end, selected=None)
    quiet_runs = {run['selection']: run for run in timeline['runs'] if run['episode'] is None}
    ids = list(dict.fromkeys(run['episode'] for run in timeline['runs'] if run['episode'] is not None))
    valid_intervals = {'all', *ids, *quiet_runs}
    if (st.session_state.get('timeline_scope') != scope
            or st.session_state.get('monitor_episode') not in valid_intervals):
        st.session_state['monitor_episode'] = 'all'
        st.session_state['timeline_scope'] = scope
    interval = st.session_state['monitor_episode']
    episode = interval if interval in ids else None
    quiet = quiet_runs.get(interval)
    timeline['selected'] = None if interval == 'all' else interval

    latest = frame.iloc[-1]
    context = frame
    row = latest
    begin, finish = start, end
    selected_episodes = ep
    state = 'Alert at last reading' if latest[f'{model}_alert'] else 'No alert at last reading'
    if episode is not None:
        hits = frame.loc[frame[f'{model}_episode_id'].eq(episode) & frame[f'{model}_alert']]
        begin, finish = hits.timestamp.iloc[0], hits.timestamp.iloc[-1]
        context = frame.loc[frame.timestamp.between(begin, finish)]
        selected_episodes = ep.loc[ep.episode_id.eq(episode)]
        row = hits.loc[hits[f'{model}_score'].idxmax()]
        state = f'Alert #{episode} · peak reading'
    elif quiet is not None:
        begin, finish = pd.Timestamp(quiet['begin']), pd.Timestamp(quiet['finish'])
        context = frame.loc[frame.timestamp.between(begin, finish)]
        selected_episodes = ep.iloc[:0]
        row = context.iloc[-1]
        state = 'No alert · last reading in period'

    sensor = st.session_state.setdefault('focus_sensor', 'TP2')
    st.session_state.setdefault('sensors', [sensor])
    reference = engineering_reference()
    averages = same_state_average(row, reference)
    tone = 'alert' if row[f'{model}_alert'] else 'quiet'
    with st.container(key='asset_overview'):
        st.html(f'<div class="asset-summary"><span class="asset-name">Air compressor</span>'
                f'<strong class="asset-state {tone}">{state}</strong>'
                f'<span class="asset-time">{row.timestamp:%d %b %Y, %H:%M:%S}</span></div>')
        if episode is not None:
            st.caption(f'Sensor readings · Alert #{episode} peak · {row.timestamp:%d %b %Y, %H:%M:%S}')
        elif quiet is not None:
            st.caption(f'No-alert period · {begin:%d %b %H:%M:%S} → {finish:%d %b %H:%M:%S}')
        with st.container(key='sensor_cards'):
            for col, (name, label, unit, _) in zip(st.columns(4), SENSOR_POINTS):
                typical = reading_text(averages, name, unit) if name in averages else 'Unavailable'
                col.button(f'{label}  \n**{reading_text(row, name, unit)}**  \nAvg · {typical}', key=f'card_{name}',
                           type='primary' if name == sensor else 'secondary', width='stretch', wrap=True,
                           on_click=select_sensor, args=(name,))
        st.caption('Avg · February–March arithmetic mean at the same compressor intake-valve state.')
        with st.container(key='timeline_heading', horizontal=True, vertical_alignment='center'):
            st.subheader('Alert timeline', width='content', help='Select an orange or green interval to review its sensor readings and scores. Dotted gaps have no readings.')
            st.html('<div class="run-key"><span class="run-alert">Alert</span><span class="run-quiet">No alert</span>'
                    '<span class="run-gap">No readings</span></div>')
        key = f'timeline_{model}_{split}_{start.value}_{end.value}'
        timeline_control(key=key, data=timeline,
                         on_picked_change=lambda: select_timeline_interval(key, valid_intervals))
        with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
            labels = {'all': f'Entire range · {len(ids)} alerts', **{item: f'Alert #{item}' for item in ids}}
            if quiet is not None:
                labels[interval] = 'No alert period'
            st.selectbox('Chart interval', list(labels), key='monitor_episode', width=216,
                         label_visibility='collapsed', format_func=labels.__getitem__)
            target = episode if episode is not None else ids[-1] if interval == 'all' and ids else None
            if target is not None:
                st.button(f'Investigate alert #{target}', on_click=open_episode, args=(split, model, target))

    model_performance(split, model)
    with st.container(key='equipment_panel'):
        inspect_equipment(context, row, sensor, model, reference, night)
    linked_charts(context, selected_episodes, model, begin, finish, reference, night)
    with st.container(key='episode_panel'):
        st.subheader('Alert records')
        episode_table(selected_episodes)


def monitor(frame,ep,model,split, *, night=False):
    reference = engineering_reference()
    latest = frame.iloc[-1]
    averages = same_state_average(latest, reference)
    state = 'Alert' if latest[f'{model}_alert'] else 'No alert'
    st.subheader(f'{state} · {latest.timestamp:%d %b %Y %H:%M:%S}')
    for col, (name, label, unit, _) in zip(st.columns(4), SENSOR_POINTS):
        col.metric(label, reading_text(latest, name, unit))
        col.caption('State avg · ' + (reading_text(averages, name, unit) if name in averages else 'Unavailable'))
    model_performance(split, model)
    with st.container(key='monitor_top'):
        left, right = st.columns([.9, 1.1])
        with left:
            show_kpis(frame, model)
        with right, st.container(key='score_panel', border=True):
            monitor_score(frame, ep, model, night=night)
    with st.container(key='sensor_panel', border=True):
        st.subheader('Sensor trends')
        sensors = st.multiselect('Sensors', data.SENSORS, default=['TP2','TP3','Motor_current'], key='sensors')
        if sensors:
            st.plotly_chart(sensor_chart(frame,model,sensors,reference=reference,night=night),
                            width='stretch',key='monitor_sensors',theme=None)
        else:
            st.info('Select at least one sensor to see its trend.')
    with st.container(key='episode_panel', border=True):
        st.subheader('Alert periods')
        st.caption('Intervals retain their original full-episode boundaries, which may extend beyond your selected dates. A single-reading episode has zero timestamp span.')
        episode_table(ep)


def investigation(ep,model,split,signature, *, night=False):
    if ep.empty:st.info('No alert episodes overlap this interval. Choose another period.');return
    lookup=ep.set_index('episode_id')
    ids=ep.episode_id.astype(int).tolist()
    with st.expander('Alert history in selected range'):
        episode_table(ep)
    with st.container(key='episode_picker', border=True):
        st.subheader('Episode details')
        selected = st.selectbox('Alert episode', ids,
            format_func=lambda x:f'#{x} · {lookup.loc[x,"start"]:%d %b %H:%M} → {lookup.loc[x,"end"]:%d %b %H:%M}',
            key=f'episode_{split}_{model}')
        event = lookup.loc[selected]
        a = pd.Timestamp(event.start) - pd.Timedelta(minutes=5)
        b = pd.Timestamp(event.end) + pd.Timedelta(minutes=5)
        context = records(split, str(a), str(b), signature)
        exact = context[context[f'{model}_alert'] & context[f'{model}_episode_id'].eq(selected)]
        if exact.empty:
            st.error('The saved episode and its observation records do not agree. Rebuild the dashboard cache.')
            return
        cols = st.columns(2)
        cols[0].metric('Episode readings', f'{len(exact):,}')
        cols[1].metric('Episode span', duration(event.span_seconds))
        st.caption(f'Full episode: {event.start} → {event.end}. The charts include five minutes of surrounding context.')
    model_performance(split, model)
    with st.container(key='score_panel', border=True):
        st.subheader('Anomaly score and evidence point')
        choice=st.selectbox('Evidence point',['Peak anomaly score','First alert','Last alert'],key='evidence_point')
        row=exact.loc[exact[f'{model}_score'].idxmax()] if choice=='Peak anomaly score' else exact.iloc[0 if choice=='First alert' else -1]
        st.caption(f'Evidence observation · {row.timestamp} · cycle {int(row.operating_cycle_id)} · segment {int(row.segment_id)}')
        current = exact[exact.operating_cycle_id.eq(row.operating_cycle_id) & exact.segment_id.eq(row.segment_id)]
        st.caption(f'COMP {row.COMP:g} · {len(current):,} flags in this recorded cycle and segment during the episode · '
                   f'Recorded cycles in episode · {exact.operating_cycle_id.nunique()}. '
                   'Cycle IDs describe the source data. The forest uses its own cycle boundaries.')
        ratios = st.columns(3)
        ratios[0].metric('IF / IF cutoff', f'{row.if_score:.4f}')
        ratios[1].metric('DAE / effective DAE cutoff', f'{row.dae_score/1.02:.4f}')
        share = row.combined_v2_oil_share
        ratios[2].metric('Oil temperature error share · 30 min',
                         f'{share:.1%}' if pd.notna(share) else 'Unavailable')
        st.markdown(f'**Alert reason** · {alert_reason(row)}', help=V3_SCORE_HELP)
        st.caption(f'Continuous agreement · {duration(row.combined_v3_agreement_s)}  |  '
                   f'Oil peak during agreement (last 60 min) · {row.combined_v3_peak_c:.2f} °C')
        st.plotly_chart(score_chart(context,model,ep[ep.episode_id.eq(selected)],model in COMBINED_MODELS,
                                    night=night), width='stretch',key='investigation_score',
                        theme=None)
    reference = engineering_reference()
    averages = same_state_average(row, reference)
    evidence=data.sensor_evidence(row,model)
    evidence.insert(2, 'State average', evidence.sensor.map(averages))
    evidence = evidence.rename(columns={'value': 'At alert'})
    evidence.insert(1, 'Unit', evidence.sensor.map({'Oil_temperature': '°C', 'Motor_current': 'A'}).fillna('bar'))
    with st.container(key='evidence_panel'):
        a,b=st.columns([1,1.3])
        with a, st.container(key='evidence_sensors', border=True):
            if model in COMBINED_MODELS or model == 'dae':
                st.subheader('Contributing sensors · DAE evidence')
                metric='reconstruction_share';label='Share of pointwise squared error (%)'
                st.caption('These bars show reconstruction errors at the selected reading. Use them to prioritize sensor checks and confirm the physical cause separately.')
            else:
                st.subheader('Sensor deviations')
                metric='absolute_z';label='Absolute training z-score'
                st.caption('Fixed Threshold uses these departures directly. They provide additional context for IF alerts.')
            order=evidence.sort_values(metric)
            fig=go.Figure(go.Bar(x=order[metric],y=order.sensor,orientation='h',
                                 marker_color=RAIL_SIGNAL if night else BLUE))
            fig.update_xaxes(title=label)
            st.plotly_chart(style_figure(fig,340,night=night),width='stretch',key='sensor_evidence',
                            theme=None)
        with b, st.container(key='evidence_observations', border=True):
            st.subheader('Observation evidence', help='At alert uses the selected evidence point. State average uses February–March readings with the same intake-valve state.')
            st.dataframe(evidence,hide_index=True,width='stretch')
    if averages:
        with st.expander('Compare a sensor with its historical average'):
            sensor = st.selectbox('Sensor to compare', data.SENSORS, index=list(data.SENSORS).index('Oil_temperature'), key='compare_sensor')
            point = evidence.loc[evidence.sensor.eq(sensor)].iloc[0]
            if pd.notna(point['State average']):
                values = [point['State average'], point['At alert']]
                comparison = go.Figure(go.Bar(x=values, y=['State average', 'At alert'], orientation='h',
                    marker_color=['#8997ac', RAIL_SIGNAL if night else BLUE],
                    text=[f'{v:.3f} {point.Unit}' for v in values], textposition='auto'))
                comparison.update_xaxes(title=f'{sensor} ({point.Unit})', rangemode='tozero')
                st.plotly_chart(style_figure(comparison,225,night=night),key='compare_reference',theme=None)
            else:
                st.caption('No matching state average.')
    with st.container(key='detail_trends', border=True):
        st.subheader('Sensor trends around the episode')
        st.plotly_chart(sensor_chart(context,model,['TP2','TP3','Motor_current'],row.timestamp,
                                     night=night),width='stretch',key='investigation_sensors',
                        theme=None)
        name = f'metropt_{split}_{model}_episode_{selected}'
        with st.container(horizontal=True):
            st.download_button('Download episode observations', episode_export(exact,model),
                               file_name=name+'.csv',mime='text/csv')
            st.download_button('Download maintenance PDF', report_pdf(exact,model,row,evidence,choice),
                               file_name=name+'.pdf',mime='application/pdf')


def review_filters():
    cases = {
        'June fault': ('2020-06-05', '2020-06-07', 'Jun 5–7'),
        'July fault': ('2020-07-15', '2020-07-15', 'Jul 15'),
        'April fault': ('2020-04-18', '2020-04-18', 'Apr 18'),
        'May fault': ('2020-05-29', '2020-05-30', 'May 29–30'),
    }
    with st.container(key='filter_bar'):
        with st.container(key='filter_controls'):
            period, interval = st.columns(2, vertical_alignment='bottom')
            with period:
                split = st.selectbox('Record period', ['test','validation'],
                    format_func=lambda x:'Jun–Sep 2020' if x=='test' else 'Apr–May 2020',
                    key='split')
            options = ['June fault','July fault'] if split=='test' else ['April fault','May fault']
            preset = interval.selectbox('Date range', [*options,'Full evaluation period','Custom dates'],
                                        format_func=lambda x: cases[x][2] if x in cases else
                                        ('Entire period' if x == 'Full evaluation period' else x),
                                        key=f'preset_{split}')
        lower, upper = data.bounds(split, db=DB)
        if preset == 'Full evaluation period':
            start, end = lower, upper
        elif preset == 'Custom dates':
            with st.container(key='custom_filter'):
                dates_col, from_col, to_col = st.columns([2,1,1])
                dates = dates_col.date_input('Dates', value=(lower.date(),min(upper,lower+pd.Timedelta(days=2)).date()),
                                            min_value=lower.date(),max_value=upper.date(),key=f'dates_{split}')
                from_time = from_col.time_input('From time', value=time(0), key=f'from_{split}')
                to_time = to_col.time_input('To time', value=time(23,59,59), key=f'to_{split}')
                if len(dates) != 2:
                    st.info('Choose a start and an end date.')
                    st.stop()
            start = pd.Timestamp(datetime.combine(dates[0], from_time))
            end = pd.Timestamp(datetime.combine(dates[1], to_time))
        else:
            a, b, _ = cases[preset]
            start = pd.Timestamp(a)
            end = pd.Timestamp(b) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        if start > end:
            st.error('The end of the interval must be on or after its start.')
            st.stop()
        st.caption(f'{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}')
    return split, start, end


def main():
    st.set_page_config(page_title='MetroPT-3 | APU review',page_icon='◈',layout='wide',initial_sidebar_state='collapsed')
    st.html(HERE / 'theme.css')
    with st.sidebar:
        st.html('''<div class="metro-brand">
          <span class="metro-mark" aria-hidden="true"></span>
          <span><strong>MetroPT-3</strong><small>APU monitoring</small></span>
        </div>''')
        design = st.selectbox('Dashboard design', ['Railway operations', 'Original layout'], key='dashboard_design')
        with st.container(key='sidebar_footer'):
            st.html('<div class="metro-footer">DETECTOR</div>')
            st.caption('Historical replay · MetroPT-3')
    railway = design == 'Railway operations'
    if st.session_state.get('view', 'Monitor') not in PAGES:
        st.session_state['view'] = 'Monitor'
    with st.container(key='appearance_bar', horizontal=True, vertical_alignment='center',
                      horizontal_alignment='distribute'):
        view = st.radio('View', list(PAGES), key='view', horizontal=True, label_visibility='collapsed', width='content')
        night = st.toggle('Night mode', key='night_mode')
    st.html(HERE / 'railway.css')
    layout_class = 'metro-railway' if railway else 'metro-original'
    color_class = 'metro-night' if night else 'metro-day'
    st.html(f'<span class="{layout_class} {color_class}" hidden></span>')
    maintenance = railway and view == 'Monitor'
    if not maintenance:
        with st.container(key='page_header'):
            heading, status = st.columns([3,1], vertical_alignment='center')
            with heading:
                st.title(view)
                st.caption(PAGES[view])
            with status:
                st.html('<div class="metro-status">Recorded telemetry</div>')
    if not DB.exists():
        st.info('Prepare the local historical data once, then refresh this page.')
        st.code('python3 dashboard/prepare_dashboard.py',language='bash')
        st.stop()
    signature=(str(DB.resolve()),DB.stat().st_size,DB.stat().st_mtime_ns)
    try:manifest = data.load_manifest(db=DB)
    except (ValueError,FileNotFoundError) as error:st.error(str(error));st.stop()
    if manifest.get('combined_policy') != 'v3':
        st.info('Upgrade the local dashboard cache to enable the final V3 detector, then refresh this page.')
        st.code('python3 dashboard/prepare_dashboard.py --upgrade-v3', language='bash')
        st.stop()
    split, start, end = review_filters()
    model = 'combined_v3'
    with st.spinner('Loading the selected historical interval…'):
        frame=records(split,str(start),str(end),signature)
        ep=episodes(split,model,str(start),str(end),signature)
    if frame.empty:st.info('There are no observations in this interval. Choose another date or time range.');return
    missing = gaps(frame)
    detector = 'Combined IF + DAE · V3'
    quality = f'{len(missing)} gap{"s" if len(missing) != 1 else ""} over 20 s · longest {duration(missing["Interval (s)"].max())}' if len(missing) else 'No internal gaps over 20 s'
    st.caption(f'{detector} · {len(frame):,} observations · {quality}')
    if len(missing):
        with st.expander('Recording gaps'):
            st.dataframe(missing, hide_index=True, width='stretch')
    if maintenance:maintenance_monitor(frame, ep, model, split, start, end, night=night)
    elif view=='Monitor':monitor(frame,ep,model,split,night=night)
    else:
        with st.container(horizontal=True):
            st.metric('Observed readings', f'{len(frame):,}', width='content')
            st.metric('Flagged readings', f'{int(frame[f"{model}_alert"].sum()):,}', width='content')
        investigation(ep,model,split,signature,night=night)


if __name__=='__main__':main()
