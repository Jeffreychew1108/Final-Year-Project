"""Rebuild report Figures 87c.8 and 87h.2 with Python and Pillow."""
import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
BLUE, ORANGE, INK = '#19577d', '#aa471b', '#202f3d'


def rows(path):
    with (ROOT / 'results' / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def label(x, y, value, size=39, colour=INK, bold=False, anchor='mm'):
    for name in (['arialbd.ttf', 'DejaVuSans-Bold.ttf'] if bold else ['arial.ttf', 'DejaVuSans.ttf']):
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            font = ImageFont.load_default(size)
    draw.text((x, y), str(value), fill=colour, font=font, anchor=anchor)


def grid(left, right, y, tick):
    draw.line((left, y, right, y), '#d7dfe4', 3)
    label(left-22, y, tick, 36, anchor='rm')


data = sorted((r for r in rows('combined_v3/sensitivity.csv') if r['split']=='test'),
              key=lambda r: float(r['temperature_floor']))
assert len(data)==9
im = Image.new('RGB', (2100, 1240), 'white')
draw = ImageDraw.Draw(im)
for top, field, title, colour, low, step in [
    (140, 'second_coverage', 'July failure-event coverage (%)', BLUE, 60, 10),
    (690, 'fp', 'Historical replay outside-window flags', ORANGE, 640, 50)
]:
    label(155, top-85, title, 44, colour, True, 'lm')
    for j in range(5):
        grid(155, 2000, top+360-90*j, low+j*step)
    points = []
    for r in data:
        t = float(r['temperature_floor'])
        value = float(r[field]) * (100 if field=='second_coverage' else 1)
        x = round(155+(t-80.55)*922.5)
        y = round(top+360-90*(value-low)/step)
        points.append((x,y))
        if t==81.55:
            for h in range(top, top+360, 25):
                draw.line((x,h,x,h+13), INK, 4)
        if top==690:
            label(x, 1100 if t!=81.55 else 1147, f'{t:.2f}', 35, INK, t==81.55)
    draw.line(points, colour, 8)
    for i,(x,y) in enumerate(points):
        draw.ellipse((x-14,y-14,x+14,y+14),colour)
        if i==4:
            draw.ellipse((x-23,y-23,x+23,y+23),outline=INK,width=5)
label(1080,55,'81.55 °C selected',39,INK,True)
label(1080,1200,'Oil-temperature threshold (°C)',40)
im.save(HERE/'figure_87c_8.png',dpi=(330,330))

metrics = {(r['split'],r['model']):r for r in rows('final_comparison/model_comparison.csv')}
im = Image.new('RGB',(2100,990),'white')
draw = ImageDraw.Draw(im)
for left,split,title in [(130,'validation','Validation'),(1170,'test','Historical replay')]:
    label(left+437,62,title,48,INK,True)
    for j in range(6):
        grid(left,left+875,815-128*j,str(j*20)+'%')
    for i,key in enumerate(['p264','v2','v3']):
        row = metrics[split,'Combined IF + DAE ('+key+')']
        centre = left+146+292*i
        label(centre,860,'V'+str(i+1),42,INK,True)
        for dx,field,colour in [(-66,'precision',BLUE),(66,'recall',ORANGE)]:
            value = 100*float(row[field])
            y = round(815-6.4*value)
            x = centre+dx
            draw.rectangle((x-59,y,x+59,815),colour)
            label(x,y-31,f'{value:.2f}',37,INK,True)
for x,title,colour in [(760,'Precision',BLUE),(1110,'Recall',ORANGE)]:
    draw.rectangle((x,920,x+52,958),colour)
    label(x+72,939,title,42,INK,False,'lm')
im.save(HERE/'figure_87h_2.png',dpi=(330,330))
