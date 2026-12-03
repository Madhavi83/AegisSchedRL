import yaml,numpy as np,torch
from aegis.sim import Simulation,delay_ms,workload,METHODS
from aegis.rl import PPO
from aegis.experiment import run_episode

def config():return yaml.safe_load(open('configs/quick.yaml'))
def test_delay():
    assert abs(delay_ms(500,.5,.1,24000,500,5)-40.433333)<1e-5
    assert abs(delay_ms(500,.5,.1,240000,1000,40)-86.883333)<1e-5

def test_gradient():
    x=torch.zeros(3,requires_grad=True);p=x.softmax(0);g=torch.autograd.grad(-.05*(1-p[2]),x,retain_graph=True)[0];z=torch.autograd.grad(p.sum(),x)[0];assert g[2]>0 and torch.allclose(z,torch.zeros(3))
def test_seed():
    c=config();assert workload(c,1,'heavy')==workload(c,1,'heavy')
def test_network():
    a=PPO(config(),1);assert sum(p.numel() for p in a.actor.parameters())==67085;assert sum(p.numel() for p in a.critic.parameters())==66305

def test_all_methods():
    c=config();c['horizon']=4;torch.set_num_threads(1)
    for m in METHODS:
        a=PPO(c,1) if m in ('aegis','unguarded','masked','lagrangian') else None
        metrics,t,_,_=run_episode(c,3,'heavy',m,a,train=a is not None)
        assert metrics['arrived']==len(t);assert 0<=metrics['sla']<=100
        if m=='aegis':assert metrics['unsafe']==0;assert abs(metrics['intervention']-metrics['fallback']-metrics['deferral'])<1e-8

def test_checkpoint(tmp_path):
    c=config();a=PPO(c,0);a.dual=float(.03);p=tmp_path/'model.pt';a.save(p);b=PPO(c,1);b.load(p);assert b.dual==a.dual;assert all(torch.equal(x,y) for x,y in zip(a.actor.parameters(),b.actor.parameters()))

def test_completed_components():
    c=config();c['horizon']=6; m,t,_,_=run_episode(c,5,'heavy','edge_first'); assert m['completed']>0
    for _,r in t[t.status=='completed'].iterrows():assert abs(sum(r.components)-(r.finish-r.arrival))<1e-7

def test_deferral_and_guard():
    c=config();sim=Simulation(c,4,'heavy');t=sim.tasks[0];sim.time=t.arrival;mask=sim.mask(t)
    for n in sim.nodes:n.unavailable=True
    assert not sim.mask(t).any();assert sim.fallback(t,sim.mask(t))==-1
