"""Clickable observed runs on a time-proportional axis."""
import pandas as pd
import streamlit as st


timeline_control = st.components.v2.component(
    "metro_alert_timeline",
    isolate_styles=False,
    html='<div class="episode-track"></div><div class="episode-axis"></div>',
    js="""
    export default function({data, parentElement, setTriggerValue}) {
        const track = parentElement.querySelector('.episode-track');
        const axis = parentElement.querySelector('.episode-axis');
        track.replaceChildren();
        for (const run of data.runs) {
            const alert = run.episode !== null;
            const bar = document.createElement('button');
            bar.type = 'button';
            bar.className = alert ? 'episode-run alarm' : 'episode-run quiet';
            bar.style.left = run.left + '%';
            bar.style.width = run.width + '%';
            bar.title = run.label;
            bar.setAttribute('aria-label', run.label);
            bar.setAttribute('aria-pressed', String(run.selection === data.selected));
            bar.onclick = () => setTriggerValue('picked', run.selection);
            track.append(bar);
        }
        axis.replaceChildren(...data.ticks.map(text => {
            const tick = document.createElement('span');
            tick.textContent = text;
            return tick;
        }));
    }
    """,
)


def timeline_data(frame, model, start, end, selected):
    duration = max(end - start, pd.Timedelta(seconds=1))

    def position(stamp):
        return float(100 * (stamp - start) / duration)

    flags = frame[f'{model}_alert']
    breaks = (flags.ne(flags.shift()) | frame.segment_id.ne(frame.segment_id.shift())
              | frame.timestamp.diff().gt(pd.Timedelta(seconds=20)))
    groups = frame.groupby(breaks.cumsum()).agg(
        begin=('timestamp', 'first'), finish=('timestamp', 'last'),
        alert=(f'{model}_alert', 'first'), episode=(f'{model}_episode_id', 'first'))
    runs = []
    for run in groups.itertuples():
        episode = int(run.episode) if run.alert else None
        selection = episode if run.alert else f'quiet:{run.begin.value}'
        label = f'Alert #{episode}' if run.alert else 'No alert'
        runs.append(dict(left=position(run.begin), width=position(run.finish) - position(run.begin),
                         episode=episode, selection=selection,
                         begin=run.begin.isoformat(), finish=run.finish.isoformat(),
                         label=f'{label} · {run.begin:%d %b %H:%M:%S} – {run.finish:%d %b %H:%M:%S}'))
    ticks = [t.strftime('%d %b %H:%M') for t in (start, start + (end - start) / 2, end)]
    return dict(runs=runs, selected=selected, ticks=ticks)
