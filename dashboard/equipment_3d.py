"""Schematic APU geometry with readings from one recorded observation."""

import numpy as np
import plotly.graph_objects as go


# Coordinates position labels on the schematic, independent of the readings.
SENSOR_POINTS = (
    ("TP2", "Compressor pressure", "bar", (-0.48, -0.48, 1.50)),
    ("TP3", "Pneumatic panel pressure", "bar", (1.90, -0.16, 1.45)),
    ("Motor_current", "Motor current", "A", (-1.83, -0.38, 1.17)),
    ("Oil_temperature", "Oil temperature", "°C", (0.55, -0.69, 0.64)),
)


def _mesh(vertices, faces, color):
    x, y, z = np.asarray(vertices).T
    i, j, k = np.asarray(faces).T
    return go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k, color=color, hoverinfo="skip",
        lighting=dict(ambient=.60, diffuse=.84, specular=.37, roughness=.48),
    )


def _box(x0, x1, y0, y1, z0, z1, color):
    vertices = [(x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0),
                (x0,y0,z1), (x1,y0,z1), (x1,y1,z1), (x0,y1,z1)]
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
             (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return _mesh(vertices, faces, color)


def _cylinder(x0, x1, radius, color, center_z=0.88):
    count = 36
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    vertices = [(x, radius * np.cos(a), center_z + radius * np.sin(a))
                for x in (x0, x1) for a in angles]
    vertices.extend([(x0, 0, center_z), (x1, 0, center_z)])
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend([(i,j,i+count), (j,j+count,i+count),
                      (2*count,j,i), (2*count+1,i+count,j+count)])
    return _mesh(vertices, faces, color)


def reading_text(row, sensor, unit):
    value = row[sensor]
    return f"{value:.2f} {unit}" if np.isfinite(value) else "Unavailable"


def equipment_figure(row, selected_sensor):
    fig = go.Figure([
        _box(-2.45,2.45,-.87,.87,.04,.19,"#344859"),
        _box(-1.73,-1.12,-.47,.47,.19,.52,"#40596b"),
        _box(-.57,.57,-.49,.49,.19,.46,"#40596b"),
        _cylinder(-2.04,-.81,.43,"#526e82"),
        _cylinder(-2.12,-2.03,.45,"#88a2b1"),
        _cylinder(-.83,-.63,.28,"#78929f"),
        _cylinder(-.65,.92,.53,"#6d899c"),
        _cylinder(.83,1.00,.55,"#90a8b5"),
        _cylinder(.99,1.42,.13,"#bd8d61"),
        _box(1.42,2.27,-.46,.46,.20,1.32,"#566f81"),
        _box(1.58,2.11,-.48,-.46,.50,1.07,"#263d4e"),
    ])
    for x in np.linspace(-1.92, -1.00, 7):
        fig.add_trace(_cylinder(x,x+.035,.455,"#6e879a"))

    names, descriptions, units, points = zip(*SENSOR_POINTS)
    x, y, z = zip(*points)
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z, mode="markers+text", text=[name.replace("_", " ") for name in names],
        textposition=["top center", "top center", "top left", "bottom right"],
        textfont=dict(size=12, color="#eef4f8"),
        marker=dict(
            size=[8 if name == selected_sensor else 5 for name in names],
            color=["#ffa15d" if name == selected_sensor else "#72d3c6" for name in names],
            line=dict(color="#12212b", width=1),
        ),
        hovertext=[f"{label}<br>{reading_text(row, name, unit)}"
                   for name, label, unit in zip(names, descriptions, units)],
        hovertemplate="%{hovertext}<extra></extra>",
    ))
    fig.update_layout(
        height=340, margin=dict(l=0,r=0,t=0,b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", uirevision="apu-schematic",
        hoverlabel=dict(bgcolor="#16242d", font_color="#eef4f8"),
        scene=dict(
            bgcolor="rgba(0,0,0,0)", aspectmode="data", dragmode="orbit",
            xaxis=dict(visible=False, range=[-2.7,2.7]),
            yaxis=dict(visible=False, range=[-1.2,1.2]),
            zaxis=dict(visible=False, range=[-.1,1.7]),
            camera=dict(eye=dict(x=1.05,y=-2.0,z=1.18)),
        ),
    )
    return fig
