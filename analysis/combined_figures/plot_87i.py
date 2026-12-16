"""Figure 87i. Run with Python and Pillow, optionally passing the FYP repository root."""
import csv
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
models = {
    "Fixed Threshold (k=5.25)": "Fixed\nThreshold",
    "Isolation Forest": "Isolation\nForest",
    "Smoothed DAE": "Denoising\nAutoencoder",
    "Combined IF + DAE (p264)": "Combined\nV1",
    "Combined IF + DAE (v2)": "Combined\nV2",
    "Combined IF + DAE (v3)": "Combined\nV3",
}
metrics = [('precision','Precision','#19577d'),('recall','Recall','#b65323'),('f1','F1-score','#268476')]
with (ROOT/'results/final_comparison/model_comparison.csv').open(encoding='utf-8-sig') as f:
    rows = {r['model']:r for r in csv.DictReader(f) if r['split']=='test'}

im = Image.new('RGB',(3000,1620),'white')
draw = ImageDraw.Draw(im)
ink = '#1c2d39'


def label(x,y,text,size,anchor='mm',bold=False):
    try:
        font = ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
    except OSError:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',size-4)
    if size==45:
        draw.rectangle((x-64,y-23,x+64,y+23),'white')
    draw.text((x,y),text,fill=ink,font=font,anchor=anchor)


for tick in range(0,101,20):
    y = 1390-12*tick
    draw.line((200,y,2960,y),'#cfd8de' if tick else '#596976',4)
    label(170,y,f'{tick}%',55,'rm')
for j,(field,title,colour) in enumerate(metrics):
    x = [870,1440,1920][j]
    draw.rectangle((x,41,x+78,97),colour)
    label(x+108,69,title,62,'lm')
    values = [100*float(rows[m][field]) for m in models]
    for i,value in enumerate(values):
        assert 0<=value<=100
        cx = 430+460*i
        x = cx+(j-1)*134
        y = round(1390-12*value)
        draw.rectangle((x-61,y,x+61,1388),colour)
        label(x,y-38,f'{value:.2f}',45,bold=value==max(values))
        if j==0:
            for k,line in enumerate(list(models.values())[i].splitlines()):
                label(cx,1460+k*71,line,60)
    print(title, [round(v,2) for v in values])
im.save(HERE/'figure_87i.png',dpi=(480,480))

