import argparse
from pathlib import Path
import yaml
from aegis.sim import METHODS,SCENARIOS
from aegis.experiment import experiment
from aegis.report import report

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/quick.yaml');p.add_argument('--out',default='results/quick');p.add_argument('--methods',nargs='+',default=list(METHODS));p.add_argument('--scenarios',nargs='+',default=list(SCENARIOS));p.add_argument('--seed-start',type=int,default=0);p.add_argument('--set',action='append',default=[]);p.add_argument('--report-only',action='store_true');a=p.parse_args();c=yaml.safe_load(Path(a.config).read_text())
    for item in a.set:
        k,v=item.split('=',1);c[k]=yaml.safe_load(v)
    if not a.report_only:experiment(c,a.out,a.methods,a.scenarios,a.seed_start)
    report(a.out)
if __name__=='__main__':main()
