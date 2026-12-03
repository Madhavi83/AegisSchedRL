import time,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .sim import Simulation,METHODS,SCENARIOS
from .rl import PPO

LEARNED={'aegis','unguarded','lagrangian','masked','no_penalty','no_balance','no_energy','no_sla','no_ranking','induced','no_retry'}

def run_episode(c,seed,scenario,method,agent=None,train=False):
    sim=Simulation(c,seed,scenario); rows=[]; weights=np.array(c['weights']); weights=weights.copy();weights[{'no_penalty':4,'no_balance':2,'no_energy':1,'no_sla':3}.get(method,4)]=0 if method in ('no_penalty','no_balance','no_energy','no_sla') else weights[4]
    pending_update=[]; losses=[]
    def final_reward(r):
        t=r['task']; completed=t.status=='completed'; delay=(t.finish-t.arrival)*1000 if completed else c['delay_scale']; sla=float(completed and t.finish<=t.due+1e-9); return float(-weights[0]*delay/c['delay_scale']-weights[1]*t.energy/c['energy_scale']-weights[2]*r['imbalance']/.5+weights[3]*sla-weights[4]*r['intervention'])
    def flush(force=False, next_state=None):
        if not train or not pending_update:return
        # Update only a closed prefix whose task outcomes are already known.
        # This avoids future-outcome leakage and keeps behavior policy fixed until update.
        if len(pending_update)<c['rollout'] and not force:return
        if not force and any(r['task'].status not in ('completed','failed','expired') and r['exe']>=0 for r in pending_update):return
        for j,r in enumerate(pending_update):
            r['reward']=(-weights[0]*min(1,max(0,(r['time']-r['task'].arrival)/r['task'].deadline))-weights[4]*r['intervention']-weights[2]*r['imbalance']/.5) if r['exe']<0 else final_reward(r)
            r['done']=force and j==len(pending_update)-1
            r['nextv']=0 if r['done'] else r['v']
        if not force and next_state is not None:
            with torch.no_grad(): pending_update[-1]['nextv']=float(agent.critic(torch.as_tensor(next_state,device=agent.device)).item())
        losses.append(agent.update(pending_update,method));pending_update.clear()
    while sim.time<c['horizon']-1e-9:
        t=sim.select(method)
        if t is not None:
            start=time.perf_counter();mask=sim.mask(t); s=sim.observe(t);flush(next_state=s);mapping=np.arange(len(mask));valid=True;lp=v=ent=0.
            # Perturb guard observations independently of physical simulator state.
            if c['noise'] or c['stale']:
                obs=s[:7*len(mask)].reshape(-1,7); est=np.array([sim.estimate(t,n) for n in sim.nodes]); mask=np.array([obs[i,0]>1-c['cpu_limit'] and obs[i,1]*n.mem>=t.mem+(1-c['memory_limit'])*n.mem and obs[i,3]<c['queue_limit'] and (not n.edge or obs[i,2]*n.initial-sim.energy(t,n)>=c['energy_reserve']*n.initial) and obs[i,5]*80<=c['latency_limit_ms'] and est[i]<=t.deadline*1000 for i,n in enumerate(sim.nodes)])
            if agent:
                valid=method!='masked' or bool(mask.any());m=mask if method=='masked' and valid else np.ones_like(mask);a,lp,v,ent=agent.act(s,m,train)
            else:a=sim.heuristic(t,method);m=np.ones_like(mask)
            exe=a; intervention=0
            if method=='masked':exe=a if valid else -1;intervention=int(not valid)
            elif method in LEARNED-{'unguarded','lagrangian','masked'}:
                fb=sim.fallback(t,mask,method);mapping=np.where(mask,np.arange(len(mask)),fb);exe=int(mapping[a]);intervention=int(not mask[a])
                if method=='induced':
                    with torch.no_grad():p=agent.dist(torch.as_tensor(s,device=agent.device)).probs.cpu().numpy();lp=float(np.log(max(1e-12,p[mapping==exe].sum())))
            cost=int(exe>=0 and not all(sim.checks(t,sim.nodes[exe])));elapsed=(time.perf_counter()-start)*1000
            if exe<0:
                if method=='no_retry':t.status='expired'
                else:sim.pending.append(t)
            else:sim.dispatch(t,exe,len(rows))
            r={'s':s,'a':a,'exe':exe,'logp':lp,'v':v,'mask':m,'mapping':mapping,'valid':valid,'task':t,'cost':cost,'intervention':intervention,'imbalance':float(np.std([n.util for n in sim.nodes])),'time':sim.time,'overhead':elapsed,'entropy':ent};rows.append(r);pending_update.append(r) if train else None
        sim.advance()
        # Do not update until all dispatch outcomes in the current rollout are known.
    sim.finish()
    flush(force=True)
    ts=sim.tasks; complete=[t for t in ts if t.status=='completed']; delays=np.array([(t.finish-t.arrival)*1000 for t in complete]);sample=np.array(sim.samples);dec=len(rows); dis=[r for r in rows if r['exe']>=0]; den=max(1,len(ts)); rewards=[final_reward(r) if r['exe']>=0 else -weights[4]*r['intervention']-weights[0]*min(1,max(0,(r['time']-r['task'].arrival)/r['task'].deadline))-weights[2]*r['imbalance']/.5 for r in rows]
    met={'method':method,'scenario':scenario,'seed':seed,'arrived':len(ts),'completed':len(complete),'late':sum(t.finish>t.due+1e-9 for t in complete),'expired':sum(t.status=='expired' for t in ts),'failed':sum(t.status=='failed' for t in ts),'unfinished':sum(t.status=='unfinished' for t in ts),'sla':100*sum(t.finish<=t.due+1e-9 for t in complete)/den,'delay_ms':float(delays.mean()) if len(delays) else np.nan,'p95_ms':float(np.percentile(delays,95)) if len(delays) else np.nan,'median_ms':float(np.median(delays)) if len(delays) else np.nan,'completion_pct':100*len(complete)/den,'throughput':len(complete)/c['horizon'],'edge_util':100*sample[:,1].mean(),'cloud_util':100*sample[:,2].mean(),'imbalance':sample[:,3].mean(),'overload_events':int(sample[:,4].sum()),'energy':sum(t.energy for t in ts if t.dispatch>=0 and t.status!='failed'),'intervention':100*sum(r['intervention'] for r in rows)/max(1,dec),'fallback':100*sum(r['intervention'] and r['exe']>=0 for r in rows)/max(1,dec),'deferral':100*sum(r['exe']<0 for r in rows)/max(1,dec),'unsafe':100*sum(r['cost'] for r in dis)/max(1,len(dis)),'overhead_ms':float(np.mean([r['overhead'] for r in rows])) if rows else 0,'reward':float(sum(rewards)),'entropy':float(np.mean([r['entropy'] for r in rows])) if rows else 0,'edge_placement':100*sum(r['exe']<c['edges'] for r in dis)/max(1,len(dis))}
    assert met['arrived']==met['completed']+met['expired']+met['failed']+met['unfinished']
    return met, pd.DataFrame([vars(t) for t in ts]),pd.DataFrame(sim.samples,columns=['time','edge_util','cloud_util','imbalance','overload']),losses

def experiment(c,out,methods,scenarios,seed_start=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1); records=[]
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=c:raise ValueError('Output directory has a different configuration; choose a new directory.')
    config_path.write_text(json.dumps(c,indent=2))
    for method in methods:
        for scenario in scenarios:
            for seed in range(seed_start,seed_start+c['seeds']):
                folder=out/method/scenario/str(seed);folder.mkdir(parents=True,exist_ok=True)
                if (folder/'metrics.json').exists():records.append(json.loads((folder/'metrics.json').read_text()));continue
                agent=PPO(c,seed) if method in LEARNED else None
                if agent:
                    hist=[]; best=-float('inf'); best_sla=-1
                    for ep in range(c['episodes']):
                        m,_,_,loss=run_episode(c,1000000+seed*10000+ep,scenario,method,agent,True);hist.append({'episode':ep+1,**m,**(loss[-1] if loss else {})})
                        val,*_=run_episode(c,2000000+seed,scenario,method,agent,False)
                        score=val['reward'];
                        if score>best and val['sla']>=best_sla-5:best=score;best_sla=val['sla'];agent.save(folder/'best.pt')
                    pd.DataFrame(hist).to_csv(folder/'training.csv',index=False);agent.load(folder/'best.pt')
                m,t,s,_=run_episode(c,seed,scenario,method,agent);t.to_csv(folder/'tasks.csv',index=False);s.to_csv(folder/'timeseries.csv',index=False);(folder/'metrics.json').write_text(json.dumps(m,indent=2));records.append(m);print(method,scenario,seed,'SLA',round(m['sla'],2),flush=True)
    pd.DataFrame(records).to_csv(out/'runs.csv',index=False);(out/'config.json').write_text(json.dumps(c,indent=2));return pd.DataFrame(records)
