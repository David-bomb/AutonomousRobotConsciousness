"""Fit failure risk and immediate irreversibility on actual ordinary and detoured outcomes."""
import json
from banks import HERE,save
from common import Status,np,torch,prefix,advance
from trials import records,maps
from route_policy import region
from risk_gate import inputs,Risk
from collect import Teacher
from torch.nn import functional as F

def data():
    xs=[];yy=[];groups=[];ts=[];rng=np.random.default_rng(791128939)
    jobs=[]
    for split in ('original','fit'):
        for r in records(split):
            seq=bytes.fromhex(r['base']['actions']);loss=r['late_failure'];ok=r['base']['outcome']=='SUCCESS'
            if not ok and not loss:continue
            jobs.append((split,r['index'],b'',seq,ok,loss['step'] if loss else -1,False))
    for r in map(json.loads,(HERE/'original-aug.jsonl').read_bytes().splitlines()):
        jobs.append(('original',r['index'],bytes.fromhex(r['prefix']),bytes.fromhex(r['base']['actions']),r['base']['outcome']=='SUCCESS',-1,True))
    for number,(split,i,start,seq,ok,last,aug) in enumerate(jobs):
        row=maps(split)[i];e,h=prefix(row,start);tt=Teacher(e.level) if not ok else None
        if not ok and aug:
            from collect import first_loss
            last=first_loss(row,start+seq,tt)
            if last is None:continue
        cand=[]
        for a in seq:
            if e.refuels and e.repairs and (ok or last-120<=e.steps<=last) and (e.steps%5==0 or not ok and last-e.steps<=18):
                v=e.view;gap=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
                if gap<=27 and (reg:=region(v)) is not None and not reg[0]:cand.append((v,h,a,e.steps))
            if not ok and e.steps>=last:break
            h=advance(e,a)
        if ok and len(cand)>10:cand=[cand[j] for j in sorted(rng.choice(len(cand),10,replace=False))]
        for v,h,a,step in cand:
            xs.append(inputs(v,h,a));yy.append([not ok,not ok and step==last]);groups.append(row['geometry']);ts.append(step)
        if number%200==199:print('risk roots',number+1,'states',len(xs),flush=True)
    np.savez_compressed(HERE/'risk-data.npz',x=np.array(xs),y=np.asarray(yy,np.float32),geom=groups,step=ts)

def fit():
    d=np.load(HERE/'risk-data.npz');x=torch.from_numpy(d['x']);y=torch.from_numpy(d['y']);g=sorted(set(d['geom']));rng=np.random.default_rng(791128940);rng.shuffle(g)
    val=np.isin(d['geom'],g[:len(g)//5]);tr=np.flatnonzero(~val);te=np.flatnonzero(val);torch.manual_seed(791128940);net=Risk(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.035)
    weight=((1-y[tr]).sum(0)/y[tr].sum(0).clamp_min(1)).clamp(1,40).sqrt();freq={k:sum(d['geom']==k) for k in g}
    w=torch.tensor([1./freq[k]**.38 for k in d['geom']],dtype=torch.float32)
    for ep in range(20):
        for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//100)):
            z=net(x[ix]);loss=F.binary_cross_entropy_with_logits(z,y[ix],reduction='none',pos_weight=weight).mean(1);loss=(w[ix]*loss).sum()/w[ix].sum();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        q=net(x[te]).sigmoid();brier=((q-y[te])**2).mean(0).tolist()
    torch.save(dict(dim=x.shape[-1],weights=net.state_dict()),HERE/'risk-head.pt');save(HERE/'risk-fit.json',dict(geometries=len(g),n=len(x),hard=int(y[:,0].sum()),immediate=int(y[:,1].sum()),hold=len(te),brier=brier));print(len(g),len(x),brier,flush=True)

if __name__=='__main__':data();fit()
