"""Figure 87j. Run in analysis/combined_figures with the prepared dashboard cache.
Optional arguments: repository root and the original MetroPT3 CSV. CSV mode uses joblib and h5py for saved weights.
"""
import sys,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve,average_precision_score

here=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]
keys=['fixed','if','dae','combined','combined_v2','combined_v3']
labels=['Fixed Threshold','Isolation Forest','DAE','Combined V1','Combined V2','Combined V3']
if len(sys.argv)>2:
    import io,json,zipfile,joblib,h5py
    sys.path.insert(0,str(root))
    from implemented_pipeline import preprocess_metropt3 as prep
    from implemented_pipeline.detector import score_split
    from dashboard.prepare_dashboard import assemble_records
    base=root/'implemented_pipeline/artifacts'
    def load(key):return json.loads((base/(key+'.json')).read_text())
    class Network:
     def predict(self,x,**kwargs):
      with zipfile.ZipFile(base/'autoencoder.keras') as z,h5py.File(io.BytesIO(z.read('model.weights.h5'))) as f:
       for i in range(6):
        w=f['layers/dense'+('_'+str(i) if i else '')+'/vars']
        x=x@w['0'][:]+w['1'][:]
        if i in (0,1,3,4):x=np.maximum(x,0)
      return x
    source=Path(sys.argv[2])
    df=prep.assign_split(prep.add_features(prep.transform_data(pd.read_csv(source,parse_dates=['timestamp']))))
    frame=df.loc[df.split=='test',prep.CONTEXT_COLUMNS+prep.ANALOG_SENSORS].reset_index(drop=True)
    del df
    print(len(frame),flush=True)
    settings=load('settings')
    scores,errors=score_split(frame,joblib.load(base/'isolation_forest.joblib'),Network(),settings,load('sensor_scaler'),load('fixed_threshold'))
    out=assemble_records(frame,scores,errors,settings['cutoffs'])[0]
    data=out
else:
    fields=['reported_failure_reference']+[k+s for k in keys for s in ('_score','_alert')]
    with sqlite3.connect((root/'outputs/metropt3_dashboard/cache.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        data=pd.read_sql_query("SELECT "+','.join(fields)+" FROM records WHERE split='test'",db)
ref=pd.read_csv(root/'results/final_comparison/model_comparison.csv').query("split=='test'").set_index('model')
names=['Fixed Threshold (k=5.25)','Isolation Forest','Smoothed DAE']+['Combined IF + DAE ('+s+')' for s in ['p264','v2','v3']]
y=data.reported_failure_reference.to_numpy(bool)
fig,axes=plt.subplots(1,2,figsize=(10,5.65),sharey=True)
fig.subplots_adjust(left=.085,right=.98,bottom=.19,top=.76,wspace=.1)
for idx,ax in enumerate(axes):
    ax.set(xlim=(0,1.025),ylim=(0,1.035),xlabel='Recall',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
    ax.set_title(['Individual detectors','Combined configurations'][idx],y=1.27,weight='bold',fontsize=13)
    ax.grid(color='#e0e6ea',lw=.65)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(y.mean(),color='#515960',ls='--',lw=1.1)
    handles=[]
    for i in range(idx*3,idx*3+3):
        key=keys[i]
        score=data[key+'_score'].to_numpy()
        flags=data[key+'_alert'].to_numpy(bool)
        assert np.array_equal(flags,score>1)
        p,r,_=precision_recall_curve(y,score,drop_intermediate=True)
        ap=average_precision_score(y,score)
        op=y[flags].mean()
        rec=flags[y].mean()
        row=ref.loc[names[i]]
        print(key,ap,op,rec)
        assert round(ap,4)==round(row.average_precision_AP,4)
        np.testing.assert_allclose([op,rec],[row.precision,row.recall])
        color=['#19577d','#b34a15','#007c68','#514294','#ba501d','#007666'][i]
        marker=['o','s','^','o','s','^'][i]
        style=['-','--','-.','-','--','-.'][i]
        ax.step(r,p,where='post',color=color,lw=1.6,ls=style)
        ax.plot(rec,op,marker=marker,ms=8,mec='white',mew=1,color=color,zorder=8)
        handles.append(Line2D([],[],color=color,ls=style,marker=marker,label=f'{labels[i]}   (AP {ap:.4f})'))
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,fontsize=11,borderaxespad=0)
axes[0].set_ylabel('Precision',fontsize=12)
fig.legend(handles=[Line2D([],[],color='#515960',ls='--',label=f'Reference-positive prevalence ({y.mean():.2%})'),Line2D([],[],color='#414951',marker='o',ls='',label='Selected operating points')],loc='lower center',ncol=2,frameon=False,fontsize=11)
fig.savefig(here/'figure_87j.png',dpi=420,bbox_inches='tight',pad_inches=.12)
