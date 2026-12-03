from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(out):
    out=Path(out);d=pd.read_csv(out/'runs.csv');fig=out/'figures';fig.mkdir(exist_ok=True); metrics=['sla','delay_ms','p95_ms','completion_pct','edge_util','cloud_util','imbalance','energy','intervention','fallback','deferral','unsafe','overhead_ms','throughput','edge_placement'];summary=d.groupby(['method','scenario'])[metrics].agg(['mean','std','count']);summary.to_csv(out/'summary.csv');comparisons=[]
    for sc,g in d.groupby('scenario'):
        for metric in ['sla','delay_ms','imbalance','energy']:
            base=g[g.method=='aegis'].set_index('seed')[metric]
            for m,h in g.groupby('method'):
                if m=='aegis':continue
                pair=pd.concat([base,h.set_index('seed')[metric]],axis=1).dropna();diff=pair.iloc[:,0]-pair.iloc[:,1];n=len(diff)
                if n<2:continue
                nz=diff[diff!=0];r=stats.rankdata(abs(nz));effect=float((r[nz>0].sum()-r[nz<0].sum())/r.sum()) if len(r) else 0.;p=stats.wilcoxon(diff).pvalue if len(nz) else 1.;ci=stats.t.interval(.95,n-1,loc=diff.mean(),scale=stats.sem(diff)) if diff.std()>0 else (diff.mean(),diff.mean());comparisons.append(dict(scenario=sc,metric=metric,baseline=m,n=n,difference=diff.mean(),ci_low=ci[0],ci_high=ci[1],p=p,effect=effect))
    a=pd.DataFrame(comparisons,columns=['scenario','metric','baseline','n','difference','ci_low','ci_high','p','effect']);a['holm_p']=np.nan
    for _,g in a.groupby(['scenario','metric']):
        ix=g.sort_values('p').index; a.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(a.loc[ix,'p'].to_numpy()*np.arange(len(ix),0,-1)))
    a.to_csv(out/'statistics.csv',index=False)
    for metric in metrics:
        means=d.pivot_table(index='scenario',columns='method',values=metric,aggfunc='mean');sd=d.pivot_table(index='scenario',columns='method',values=metric,aggfunc='std').reindex_like(means).fillna(0)
        if means.empty:continue
        ax=means.plot.bar(yerr=sd,figsize=(12,5),capsize=2);ax.set_ylabel(metric);ax.set_xlabel('Workload scenario');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));plt.tight_layout();plt.savefig(fig/f'{metric}.png',dpi=600);plt.savefig(fig/f'{metric}.pdf');plt.close()
    for p in out.glob('*/*/*/training.csv'):
        h=pd.read_csv(p);ax=h.plot(x='episode',y='reward',legend=False);ax.set_ylabel('Episodic reward');plt.tight_layout();plt.savefig(p.parent/'learning.png',dpi=300);plt.close()
