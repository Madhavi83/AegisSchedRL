import argparse,json
from pathlib import Path
import yaml,pandas as pd
from aegis.sim import workload,SCENARIOS,Simulation
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/full.yaml');p.add_argument('--out',default='data');a=p.parse_args();c=yaml.safe_load(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for seed in range(c['seeds']):
        for scenario in SCENARIOS:
            folder=out/scenario;folder.mkdir(exist_ok=True);pd.DataFrame([vars(t) for t in workload(c,seed,scenario)]).to_csv(folder/f'{seed}.csv',index=False)
        sim=Simulation(c,seed,'light');pd.DataFrame([{k:v for k,v in vars(n).items() if k not in ['queue','running']} for n in sim.nodes]).to_csv(out/f'nodes_{seed}.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'config':c,'seeds':list(range(c['seeds'])),'scenarios':SCENARIOS},indent=2))
