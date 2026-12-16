"""Draw Figure 90a with Pillow. Run with Python 3 and Pillow >=10."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
S=3
im=Image.new("RGB",(1120*S,1320*S),"white")
d=ImageDraw.Draw(im)
navy="#183D59"; teal="#066A65"; ink="#163348"; rule="#47687B"
def font(size,b):
    for name in (("arialbd.ttf","DejaVuSans-Bold.ttf") if b else ("arial.ttf","DejaVuSans.ttf")):
        try:return ImageFont.truetype(name,size*S)
        except OSError:pass
    raise RuntimeError("Install Arial or DejaVu Sans")
def label(x,y,t,size=23,b=False,color=ink,width=1100):
    while d.textlength(t,font=font(size,b))>(width-16)*S:size-=1
    d.text((x*S,y*S),t,font=font(size,b),anchor="mm",fill=color)
def rect(a,b,c,e,fill,outline):
    d.rectangle((a*S,b*S,c*S,e*S),fill=fill,outline=outline,width=2*S)
def box(x,y,w,h,title,*body,accent=navy,fill="white"):
    rect(x,y,x+w,y+h,fill,accent)
    mid=x+w/2; cy=y+h/2-len(body)*15
    label(mid,cy,title,25,True,accent,w)
    for j,line in enumerate(body):label(mid,cy+32+30*j,line,23,False,ink,w)
def arrow(x,y,end):
    d.line((x*S,y*S,x*S,(end-9)*S),fill=rule,width=3*S)
    d.polygon([(x*S,(end-1)*S),((x-8)*S,(end-14)*S),((x+8)*S,(end-14)*S)],fill=rule)
def band(y,title):
    rect(0,y,1120,y+48,navy,navy)
    d.text((20*S,(y+24)*S),title,font=font(25,True),anchor="lm",fill="white")
band(0,"01    Offline analytical processing")
box(1,64,1118,58,"Preprocessed MetroPT-3 observations and retained model artefacts",fill="#ECF3F8")
for x in (193,591,960):arrow(x,122,153)
box(1,153,384,106,"Isolation Forest (IF)","Running-cycle statistics","IF threshold ratio")
box(399,153,384,106,"Denoising autoencoder (DAE)","Sensor reconstruction errors","DAE threshold ratio")
for x in (193,591):arrow(x,259,290)
box(1,290,782,82,"Combined V1  ·  Model agreement","IF ratio > 1.00 and DAE ratio > 1.02",fill="#ECF3F8")
for x in (193,591):arrow(x,372,403)
box(1,403,384,148,"V2 retention rule","IF ratio ≥ 1.12 or","30-minute median oil-error","share ≤ 40%",accent=teal,fill="#EAF6F3")
box(399,403,384,148,"Thermal override","Agreement ≥ 60 s and peak","oil temperature ≥ 81.55°C in the","last 60 min of the same run",accent=teal,fill="#EAF6F3")
for x in (193,591):arrow(x,551,582)
box(1,582,782,91,"Combined V3  ·  Retain a V1 flag if either route passes","Group flags into episodes by time and recording segment",accent=teal,fill="#EAF6F3")
box(800,153,319,201,"Comparison only","Fixed Threshold","baseline and individual","IF and DAE decisions",accent=rule,fill="#F3F5F7")
arrow(960,354,484)
box(800,484,319,189,"Historical evaluation","Compare the three","individual detectors","with V1, V2 and V3",accent=rule,fill="#F3F5F7")

for x in (392,960):arrow(x,673,706)
band(706,"02    Local data storage")
box(1,771,651,147,"SQLite database","Sensor readings, scores, flags and episodes","Reconstruction errors, V3 decision evidence","and preparation metadata")
box(668,771,451,147,"Supporting files","Model comparison and event timing","Historical sensor averages","by compressor state")
for x in (326,893):arrow(x,918,950)
band(950,"03    Dashboard presentation")
box(1,1015,1118,69,"Local Streamlit server  ·  Read stored results and render Plotly charts",fill="#ECF3F8")
for x in (276,845):arrow(x,1084,1114)
box(1,1114,550,113,"Monitor","Sensor trends, anomaly scores, alerts","and recording gaps")
box(569,1114,550,113,"Alert Investigation","Episode details, sensor evidence","and CSV or PDF export")
for x in (276,845):arrow(x,1227,1257)
box(1,1257,1118,61,"Maintenance users  ·  Web browser with access to model performance in both views",fill="#ECF3F8")
im.save(Path(__file__).with_name("figure_90a.png"),dpi=(540,540))

