"""Run in analysis/combined_figures. Uses dashboard cache or a July records CSV."""
import sys
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as dates

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]
df = pd.read_csv(root/'results/final_comparison/detection_timing.csv').query("split=='test'")
models = ['Fixed Threshold (k=5.25)','Isolation Forest','Smoothed DAE'] + [
    f'Combined IF + DAE ({key})' for key in ['p264','v2','v3']]
labels = ['Fixed Threshold','Isolation Forest','DAE','Combined V1','Combined V2','Combined V3']
events = [df[df.start.str.startswith(month)].set_index('model').loc[models]
          for month in ['2020-06','2020-07']]
coverage = [100*e.flagged_rows/e.reference_rows for e in events]
pooled = 100*sum(e.flagged_rows for e in events)/sum(e.reference_rows for e in events)
colors = ['#19577d','#ae481b']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True})
def save(fig,name):
    fig.savefig(here/f'figure_87{name}.png',dpi=360,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def compare(name,series,titles,timing=False):
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.8),sharey=True,layout='constrained')
    for panel,(ax,values,title,color) in enumerate(zip(axes,series,titles,colors)):
        ax.set_title(title,weight='bold',fontsize=12)
        ax.set_yticks(range(6),labels)
        ax.set_ylim(5.55,-.55)
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='x',color='#dce3e7')
        limit = [8,200][panel] if timing else 100
        ax.set_xlim(-limit*.02,limit*1.07)
        ax.set_xlabel('Delay (minutes)' if timing else 'Coverage (%)' if name=='l' else 'Percentage (%)')
        for i,v in enumerate(values):
            if pd.isna(v):
                ax.text(0,i,'Not detected',va='center',style='italic')
                continue
            if timing:
                h,rem=divmod(int(v),3600)
                m,s=divmod(rem,60)
                label=' '.join(f'{n} {unit}' for n,unit in [(h,'h'),(m,'min'),(s,'s')] if n) or '0 s'
                v=v/60
                ax.hlines(i,0,v,color=color,lw=3)
                ax.plot(v,i,'o',color=color)
                ax.text(v/2 if v>limit*.5 else v+.05*limit,i-.17 if v>limit*.5 else i,label,
                        ha='center' if v>limit*.5 else 'left',va='bottom' if v>limit*.5 else 'center',fontsize=10)
            else:
                ax.barh(i,v,color=color,height=.64)
                ax.text(v-3 if v>30 else v+3,i,f'{v:.2f}',color='white' if v>30 else color,
                        ha='right' if v>30 else 'left',va='center',weight='bold')
    save(fig,name)

compare('l',coverage,['June','July'])
compare('m',[e.delay_seconds for e in events],['June','July'],True)
compare('m_1',[pooled,sum(coverage)/2],['Overall recall','Macro-average coverage'])
if len(sys.argv)>2:
    july=pd.read_csv(sys.argv[2],parse_dates=['timestamp'])
else:
    with sqlite3.connect((root/'outputs/metropt3_dashboard/cache.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        july=pd.read_sql_query("SELECT * FROM records WHERE split='test' AND reported_failure_reference=1 ORDER BY timestamp_ns DESC LIMIT 1622",db).iloc[::-1]
    july['timestamp']=pd.to_datetime(july.timestamp_ns,unit='ns')
assert len(july)==1622 and july.combined_v3_override.sum()==1563
t=july.timestamp
fig,axes=plt.subplots(5,1,figsize=(9.4,7.5),sharex=True,layout='constrained',height_ratios=[2,1.45,1.6,1.6,1.5])
for ax,values,cut,label in zip(axes,[july.if_score,100*july.combined_v2_oil_share,july.combined_v3_agreement_s/60,july.combined_v3_peak_c],
                               [1.12,40,1,81.55],['IF ratio','Oil error\nshare (%)','Agreement\n(min)', 'Peak oil\ntemp. (°C)']):
    ax.plot(t,values,color=colors[0],lw=1.4)
    ax.axhline(cut,color=colors[1],ls='--')
    ax.text(1.01,cut,str(cut),transform=ax.get_yaxis_transform(),va='center',color=colors[1])
    ax.set_ylabel(label)
    ax.margins(y=.18)
axes[0].annotate('First V2 flag  17:24:39', xy=(t[july.combined_v2_alert.astype(bool)].iloc[0],1.1254),
                 xytext=(t.iloc[660],.86),arrowprops=dict(arrowstyle='->',color='#304350'),fontsize=10)
axes[2].text(.99,.84,'1 min = 60 s',transform=axes[2].transAxes,ha='right',color=colors[1],fontsize=10)
for i,key in enumerate(['combined_alert','combined_v2_alert','combined_v3_alert']):
    active=t[july[key].astype(bool)]
    axes[4].scatter(active,np.full(len(active),i),marker='|',s=100,color=[colors[0],colors[1],'#087661'][i])
axes[4].set_yticks(range(3),['V1','V2','V3'])
axes[4].set_ylim(2.6,-.6)
axes[4].set_ylabel('Flags')
axes[4].set_xlim(t.min(),t.max())
axes[4].xaxis.set_major_locator(dates.MinuteLocator(byminute=[0,30]))
axes[4].xaxis.set_major_formatter(dates.DateFormatter('%H:%M'))
axes[4].set_xlabel('15 July 2020')
for ax in axes:
    ax.grid(axis='x',color='#dce3e7')
save(fig,'l_1')
