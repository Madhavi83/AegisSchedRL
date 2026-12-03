import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

class PPO:
    def __init__(self,c,seed):
        torch.manual_seed(seed);self.c=c;self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); n=c['edges']+c['clouds'];d=7*n+6
        def net(out):return nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,out)).to(self.device)
        self.actor=net(n);self.critic=net(1);self.ao=torch.optim.Adam(self.actor.parameters(),lr=c['actor_lr']);self.co=torch.optim.Adam(self.critic.parameters(),lr=c['critic_lr']);self.dual=0.;self.rng=np.random.default_rng(seed)
    def dist(self,s,mask=None):
        logits=self.actor(s)
        if mask is not None:logits=logits.masked_fill(~mask,-1e9)
        return Categorical(logits=logits)
    @torch.no_grad()
    def act(self,s,mask=None,train=True):
        s=torch.as_tensor(s,device=self.device);m=None if mask is None else torch.as_tensor(mask,device=self.device);d=self.dist(s,m);a=d.sample() if train else d.probs.argmax();return int(a),float(d.log_prob(a)),float(self.critic(s).item()),float(d.entropy())
    def update(self,rows,method):
        if not rows:return {}
        c=self.c; dev=self.device
        def tensor(x,dtype=torch.float32):return torch.as_tensor(np.asarray(x),dtype=dtype,device=dev)
        s=tensor([r['s'] for r in rows]);a=tensor([r['a'] for r in rows],torch.long);old=tensor([r['logp'] for r in rows]);v=np.array([r['v'] for r in rows]);rew=np.array([r['reward'] for r in rows]);cost=np.array([r['cost'] for r in rows]); valid=tensor([r['valid'] for r in rows],torch.bool)
        if method=='lagrangian':rew-=self.dual*cost;self.dual=float(max(0,self.dual+.01*(cost.mean()-.05)))
        adv=np.zeros(len(rows));g=0
        for i in range(len(rows)-1,-1,-1):
            done=rows[i]['done'];nextv=0 if done else (v[i+1] if i+1<len(rows) else rows[i]['nextv']);g=rew[i]+c['gamma']*nextv-v[i]+c['gamma']*c['lambda']*(1-done)*g;adv[i]=g
        target=tensor(adv+v);adv=tensor((adv-adv.mean())/(adv.std()+1e-8));mask=tensor([r['mask'] for r in rows],torch.bool);mapping=tensor([r['mapping'] for r in rows],torch.long);exe=tensor([r['exe'] for r in rows],torch.long)
        losses=[]
        for _ in range(c['updates']):
            for idx in np.array_split(self.rng.permutation(len(rows)),max(1,int(np.ceil(len(rows)/c['batch'])))):
                ix=tensor(idx,torch.long);d=self.dist(s[ix],mask[ix] if method=='masked' else None);lp=d.log_prob(a[ix]);
                if method=='induced':lp=(d.probs*(mapping[ix]==exe[ix,None])).sum(-1).clamp_min(1e-12).log()
                ratio=(lp-old[ix]).exp(); obj=torch.minimum(ratio*adv[ix],ratio.clamp(1-c['clip'],1+c['clip'])*adv[ix]); ok=valid[ix]; al=-(obj[ok]+c['entropy']*d.entropy()[ok]).mean() if ok.any() else lp.sum()*0
                vl=(self.critic(s[ix]).squeeze(-1)-target[ix]).square().mean();self.ao.zero_grad();al.backward();nn.utils.clip_grad_norm_(self.actor.parameters(),.5);self.ao.step();self.co.zero_grad();(c['value_coef']*vl).backward();nn.utils.clip_grad_norm_(self.critic.parameters(),.5);self.co.step();losses.append([float(al.detach()),float(vl.detach())])
        return {'actor_loss':float(np.mean(losses,axis=0)[0]),'critic_loss':float(np.mean(losses,axis=0)[1]),'dual':self.dual}
    def save(self,path):torch.save({'actor':self.actor.state_dict(),'critic':self.critic.state_dict(),'actor_optimizer':self.ao.state_dict(),'critic_optimizer':self.co.state_dict(),'dual':float(self.dual)},path)
    def load(self,path):
        x=torch.load(path,map_location=self.device,weights_only=True);self.actor.load_state_dict(x['actor']);self.critic.load_state_dict(x['critic']);self.ao.load_state_dict(x['actor_optimizer']);self.co.load_state_dict(x['critic_optimizer']);self.dual=x['dual']
