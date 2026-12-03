from dataclasses import dataclass, field
import heapq
import numpy as np

@dataclass
class Task:
    id: int
    arrival: float
    work: float
    mem: float
    inp: float
    out: float
    priority: int
    deadline: float
    status: str = 'pending'
    node: int = -1
    dispatch: float = -1
    finish: float = -1
    energy: float = 0
    origin: int = -1
    components: list = field(default_factory=list)
    @property
    def due(self): return self.arrival + self.deadline

@dataclass
class Node:
    id: int
    edge: bool
    rate: float
    mem: float
    capacity: int
    bw: float
    latency: float
    initial: float
    energy: float
    queue: list = field(default_factory=list)
    running: object = None
    remaining: float = 0
    bg: float = 0
    bandwidth: float = 0
    prop: float = 0
    unavailable: bool = False
    @property
    def speed(self): return max(1, self.rate*(1-self.bg))
    @property
    def used(self): return sum(t.mem for _,_,_,t in self.queue)+(self.running.mem if self.running else 0)
    @property
    def util(self): return 1.0 if self.running else self.bg

SCENARIOS = ('light','moderate','heavy','bursty')
METHODS = ('edge_first','cloud_first','latency_aware','edf','priority_aware','unguarded','lagrangian','masked','aegis')

def workload(c, seed, scenario):
    r=np.random.default_rng(seed); tasks=[]
    for k in range(round(c['horizon']/c['dt'])):
        now=k*c['dt']; rate={'light':2,'moderate':5,'heavy':8,'bursty':2 if int(now/c['burst_period'])%2==0 else 10}[scenario]
        for a in sorted(r.uniform(now,now+c['dt'],r.poisson(rate*c['dt']))):
            tasks.append(Task(len(tasks),float(a),min(10000,500+r.exponential(350)),r.uniform(128,2048),min(20,.5+r.exponential(.25)),min(5,.1+r.exponential(.05)),int(r.integers(1,6)),r.uniform(.1,1)))
    return tasks

def delay_ms(work, inp, out, speed, bw, prop, wait=0):
    return wait+1000*work/speed+8000*(inp+out)/bw+2*prop

class Simulation:
    def __init__(self,c,seed,scenario):
        self.c=c; self.seed=seed; self.scenario=scenario; self.tasks=workload(c,seed,scenario); self.r=np.random.default_rng(seed+100000); self.obs_rng=np.random.default_rng(seed+200000)
        self.nodes=[]; self.time=0.; self.index=0; self.pending=[]; self.returns=[]; self.inflight=[]; self.events=[]; self.history=[]; self.decisions=[]; self.samples=[]; self.rewards={}; self.current=None; self.tick=0
        for i in range(c['edges']+c['clouds']):
            edge=i<c['edges']; r=self.r; e=r.uniform(20000,40000) if edge else 1e12
            n=Node(i,edge,r.uniform(2000,6000)*4 if edge else r.uniform(15000,30000)*8,r.uniform(4,8)*1024 if edge else r.uniform(32,64)*1024,20 if edge else 100,r.uniform(100,500) if edge else r.uniform(500,1000),r.uniform(5,20) if edge else r.uniform(40,80),e,e); n.bandwidth=n.bw;n.prop=n.latency;self.nodes.append(n)
    def energy(self,t,n): return self.c['energy_per_mi']*t.work*(1 if n.edge else 1.5)+self.c['energy_per_mb']*(t.inp+t.out)
    def estimate(self,t,n):
        ahead=sum(x[3].work for x in n.queue if x[:3]<=(-t.priority,t.due,t.id)); ahead+=n.remaining+sum(x[2].work for x in self.inflight if x[1]==n.id)
        return delay_ms(t.work,t.inp,t.out,n.speed,n.bandwidth,n.prop,1000*(self.time-t.arrival+ahead/n.speed))
    def checks(self,t,n):
        c=self.c; incoming=[x[2] for x in self.inflight if x[1]==n.id]; mem=n.used+sum(x.mem for x in incoming)
        # Admission CPU is residual background rate; jobs occupy all PEs serially.
        return (not n.unavailable and n.bg<c['cpu_limit'],mem+t.mem<=c['memory_limit']*n.mem,len(n.queue)+len(incoming)<int(c['queue_limit']*n.capacity),not n.edge or n.energy-self.energy(t,n)>=c['energy_reserve']*n.initial,n.prop<=c['latency_limit_ms'],self.estimate(t,n)<=1000*t.deadline)
    def mask(self,t): return np.array([all(self.checks(t,n)) for n in self.nodes],dtype=bool)
    def fallback(self,t,mask,variant='aegis'):
        ids=np.flatnonzero(mask); edges=[i for i in ids if self.nodes[i].edge]; ids=edges or list(ids)
        if not ids:return -1
        w=self.c['fallback_weights']; return min(ids,key=lambda i: (self.estimate(t,self.nodes[i]) if variant=='no_ranking' else w[0]*self.nodes[i].util+w[1]*self.estimate(t,self.nodes[i])/self.c['delay_scale']+w[2]*self.nodes[i].prop/80,i))
    def observe(self,t):
        raw=[]
        for n in self.nodes: raw.extend([1-n.bg,(n.mem-n.used)/n.mem,n.energy/n.initial,len(n.queue)/n.capacity,n.speed/240000,n.prop/80,n.bandwidth/1000])
        raw.extend([t.work/10000,t.mem/2048,t.inp/20,t.out/5,t.priority/5,max(0,t.due-self.time)])
        a=np.asarray(raw,np.float32); self.history.append(a.copy()); a=self.history[max(0,len(self.history)-1-int(self.c['stale']))].copy(); a+=self.obs_rng.normal(0,self.c['noise'],a.shape).astype(np.float32);return np.clip(a,0,1)
    def select(self,method):
        while self.index<len(self.tasks) and self.tasks[self.index].arrival<=self.time+1e-9:
            self.pending.append(self.tasks[self.index]);self.index+=1
        kept=[]
        for t in self.pending:
            # Expire only when no optimistic physical completion can meet deadline.
            best=min(delay_ms(t.work,t.inp,t.out,n.rate,n.bw,n.latency,1000*(self.time-t.arrival)) for n in self.nodes)
            if method in ('aegis','masked','no_penalty','no_balance','no_energy','no_sla','no_ranking','induced','no_retry') and (self.time>=t.due or best>1000*t.deadline): t.status='expired'
            else: kept.append(t)
        self.pending=kept
        if not kept:return None
        t=min(kept,key=(lambda t:(t.due,-t.priority,t.arrival,t.id)) if method=='edf' else (lambda t:(-t.priority,t.due,t.arrival,t.id))); self.pending.remove(t);return t
    def dispatch(self,t,i,origin):
        n=self.nodes[i]; t.node=i;t.dispatch=self.time;t.origin=origin;t.energy=self.energy(t,n)
        incoming=[x[2] for x in self.inflight if x[1]==i]
        if n.unavailable or n.used+sum(x.mem for x in incoming)+t.mem>n.mem or len(n.queue)+len(incoming)>=n.capacity or (n.edge and n.energy<t.energy):t.status='failed';t.energy=0; return False
        n.energy-=t.energy if n.edge else 0;t.status='transmitting'; tx=(n.prop+8000*t.inp/n.bandwidth)/1000;t.components=[self.time-t.arrival,tx,0,0,0];self.inflight.append((self.time+tx,i,t));return True
    def advance(self):
        end=min(self.time+self.c['dt'],self.c['horizon']); now=self.time; area=np.zeros(len(self.nodes))
        # Exact within-epoch event progression, piecewise constant rates.
        while now<end-1e-10:
            for n in self.nodes:
                if n.running is None and n.queue and not n.unavailable:
                    _,_,_,t=heapq.heappop(n.queue);n.running=t;n.remaining=t.work;t.status='running';t.components[2]=now-t.dispatch-t.components[1]
            nxt=min([end]+[x[0] for x in self.inflight]+[x[0] for x in self.returns]+[now+n.remaining/n.speed for n in self.nodes if n.running and not n.unavailable]); delta=max(0,nxt-now)
            for n in self.nodes:
                area[n.id]+=delta*(n.util if not n.unavailable else 0)
                if n.running:
                    n.running.components[3]+=delta
                    if not n.unavailable:n.remaining=max(0,n.remaining-delta*n.speed)
            now=nxt
            for n in self.nodes:
                if n.running and n.remaining<=1e-7:
                    t=n.running;n.running=None;t.status='returning';ret=(n.prop+8000*t.out/n.bandwidth)/1000;t.components[4]=ret;self.returns.append((now+ret,t))
            for x in self.inflight[:]:
                if x[0]<=now+1e-9:
                    self.inflight.remove(x);t=x[2];t.status='queued';heapq.heappush(self.nodes[x[1]].queue,(-t.priority,t.due,t.id,t))
            for x in self.returns[:]:
                if x[0]<=now+1e-9:self.returns.remove(x);x[1].finish=x[0];x[1].status='completed'
        self.time=end;self.tick+=1
        u=area/max(1e-12,end-(self.time-self.c['dt']));self.samples.append([self.time,u[:self.c['edges']].mean(),u[self.c['edges']:].mean(),u.std(),sum(n.util>self.c['cpu_limit'] or n.used/n.mem>self.c['memory_limit'] or len(n.queue)>=n.capacity for n in self.nodes)])
        for n in self.nodes:
            n.bg=float(self.r.uniform(0,self.c['background'])); n.bandwidth=n.bw*max(.1,1+self.r.uniform(-self.c['network_noise'],self.c['network_noise']));n.prop=n.latency*max(.1,1+self.r.uniform(-self.c['network_noise'],self.c['network_noise']));n.unavailable=self.r.random()<self.c['outage']
    def heuristic(self,t,m):
        ns=self.nodes; cap=[n for n in ns if n.used+t.mem<=n.mem and n.bg<self.c['cpu_limit']]; e=[n for n in cap if n.edge];cl=[n for n in cap if not n.edge]; low=lambda xs:min(xs,key=lambda n:(n.util,n.id)).id
        if m=='edge_first':return low(e or cl or ns)
        if m=='cloud_first':return max(cl,key=lambda n:n.rate*(1-n.util)).id if cl else low(e or ns)
        if m=='priority_aware':return min([n for n in ns if n.edge],key=lambda n:n.prop).id if t.priority>=4 else low([n for n in ns if not n.edge])
        return min(cap or ns,key=lambda n:self.estimate(t,n)).id if m=='edf' else min(ns,key=lambda n:self.estimate(t,n)).id
    def finish(self):
        for t in self.tasks:
            if t.status not in ('completed','failed','expired'):t.status='unfinished'
