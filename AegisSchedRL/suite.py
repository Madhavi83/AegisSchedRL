import argparse
from pathlib import Path
import yaml
from aegis.experiment import experiment
from aegis.report import report
from aegis.sim import SCENARIOS

def main():
    p=argparse.ArgumentParser();p.add_argument('suite',choices=['ablation','robustness','sensitivity','scalability']);p.add_argument('--config',default='configs/quick.yaml');p.add_argument('--out',default='results');p.add_argument('--scenarios',nargs='+',default=['heavy','bursty']);a=p.parse_args();c=yaml.safe_load(Path(a.config).read_text());root=Path(a.out)/a.suite
    if a.suite=='ablation':
        experiment(c,root,['aegis','unguarded','no_penalty','no_balance','no_energy','no_sla','no_ranking','induced','no_retry'],a.scenarios);report(root);return
    if a.suite=='robustness': grid=[(f'noise_{x}',{'noise':x}) for x in [0,.05,.1,.2]]+[(f'stale_{x}',{'stale':x}) for x in [1,2,5]]+[(f'outage_{x}',{'outage':x}) for x in [.1,.2,.3]]
    elif a.suite=='sensitivity':grid=[(f'cpu_{x}',{'cpu_limit':x}) for x in [.8,.85,.9,.95]]+[(f'queue_{x}',{'queue_limit':x}) for x in [.7,.8,.9,1]]+[(f'lr_{x}',{'actor_lr':x}) for x in [.0001,.0003,.001]]+[(f'penalty_{x}',{'weights':[*c['weights'][:4],x]}) for x in [0,.025,.05,.1,.2]]
    else:grid=[(f'nodes_{13*x}',{'edges':10*x,'clouds':3*x}) for x in [1,2,4,8]]
    import pandas as pd
    rows=[]
    for name,override in grid:
        df=experiment({**c,**override},root/name,['aegis'],a.scenarios);df['setting']=name;rows.append(df)
    root.mkdir(exist_ok=True,parents=True);pd.concat(rows,ignore_index=True).to_csv(root/'suite_runs.csv',index=False)
    import matplotlib.pyplot as plt
    for metric in ['sla','delay_ms','overhead_ms','unsafe','intervention']:
        df=pd.concat(rows,ignore_index=True);ax=df.groupby(['setting','scenario'])[metric].mean().unstack().plot.bar(figsize=(12,5));ax.set_ylabel(metric);plt.tight_layout();plt.savefig(root/f'{metric}.png',dpi=600);plt.close()
if __name__=='__main__':main()
