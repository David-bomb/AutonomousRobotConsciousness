"""Normal canonical simulation. All privileged arms are evaluation-only diagnostics."""
import argparse,json,os,sys
from collections import defaultdict
from copy import copy
from functools import lru_cache
import numpy as np
from banks_delay import HERE,DIP,FAM,lines
from native_delay import oracle,INF
sys.path.insert(0,str(DIP));sys.path.insert(0,str(FAM))
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
import torch
torch.set_num_threads(1)
MOVES=tuple(Move)
def env(r):return Environment(Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']])),health_period=2)
def clone(e):c=copy(e);c._memory=copy(e._memory);return c
@lru_cache(1)
def parent():
    from fuel_entry import load
    return load((FAM/'selection.json').read_bytes()).parent
@lru_cache(4096)
def base(v,h):return parent().scores(v,h)
def privileged(name,e,r,q):
    b=int(q.argmax())
    if name=='wave9':return b
    if name in ('clockless-zero','clockless-margin'):
        proxy=copy(e);proxy.limit=10**7;dx=oracle(r,proxy);name='oracle-zero' if name=='clockless-zero' else 'oracle-margin'
    else:dx=oracle(r,e)
    feas=dx<INF;ok=feas[:,0]
    if not ok.any():return b
    if name=='oracle-zero':
        # If the parent would lose reachability, commit to one shortest-path step.
        if ok[b]:return b
        return int(np.argmax(np.where(dx[:,0]==dx[:,0].min(),q,-1e30)))
    area=feas.sum(1);best=area.max()
    if name=='oracle-margin' and e.fuel-e.view.fuel_distance>0 and area[b]>=best-1 and ok[b]:return b
    if name=='oracle-early' and (e.refuels or e.repairs):return b
    if name=='oracle-late' and not(e.refuels or e.repairs):return b
    allowed=ok&(area>=best)
    if name=='oracle-always':return int(np.argmax(np.where(allowed,q,-1e30)))
    if ok[b] and area[b]>=best-1:return b
    # Break ties by actual shortest remaining cost and the frozen parent.
    minimum=dx[allowed,0].min();return int(np.argmax(np.where(allowed&(dx[:,0]==minimum),q,-1e30)))
class LoggedProposal:
    def __init__(self,a,v,h):self.a=a;self.v=v;self.h=h
    def argmax(self):return self.a
    def __array__(self,dtype=None,copy=None):
        q=base(self.v,self.h);assert int(q.argmax())==self.a
        return np.asarray(q,dtype=dtype)
def ride(r,names,student=None,baseline_path=None):
    traces={n:(bytearray(),[]) for n in names};done={};todo=[(env(r),(None,None),list(names),baseline_path is not None)]
    while todo:
        e,h,ns,same=todo.pop();seen={}
        while e.status==Status.RUNNING:
            if student is not None or all(n in ('wave9','clockless-zero','clockless-margin') for n in ns):
                key=(e.view,h,e.steps%2,tuple(ns));prior=seen.get(key)
                if prior is None:
                    seen[key]=(e.steps,e.refuels,e.repairs,{n:len(traces[n][1]) for n in ns})
                else:
                    before,bf,br,ed0=prior;period=e.steps-before;times=(e.limit-e.steps-1)//period
                    if times:
                        for n in ns:
                            aa,ed=traces[n];fragment=bytes(aa[before:]);events=ed[ed0[n]:];aa.extend(fragment*times)
                            for rep in range(1,times+1):ed.extend([[z[0]+rep*period,*z[1:]] for z in events])
                        e.refuels+=times*(e.refuels-bf);e.repairs+=times*(e.repairs-br);e.steps+=times*period
            v=e.view;q=LoggedProposal(baseline_path[e.steps],v,h) if same else base(v,h);b=int(q.argmax());groups=defaultdict(list)
            for n in ns:
                a=privileged(n,e,r,q) if student is None else student(n,v,h,q);aa,ed=traces[n];aa.append(a)
                if a!=b:ed.append([e.steps,b,a,v.fuel,v.fuel_distance,v.health,v.repair_distance])
                groups[a].append(n)
            h=(v.fuel_distance,v.repair_distance);items=list(groups.items());a,ns=items.pop()
            for j,others in items:
                c=clone(e);c.step(MOVES[j]);todo.append((c,h,others,same and j==b))
            same=same and a==b;e.step(MOVES[a])
        for n in ns:
            aa,ed=traces[n];done[n]=dict(outcome=e.status.name,actions=aa.hex(),length=len(aa),changes=ed,fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs)
    return done
def run(bank,names,fn,tag,offset,stride,indices=None):
    maps=lines(HERE/(bank+'-maps.jsonl'));out=HERE/('runs-'+tag+'-'+bank);out.mkdir(exist_ok=True)
    order=indices if indices is not None else [u+25*t for u in range(25) for t in range(4)]
    for i in order[offset::stride]:
        dest=out/f'{i:03}.json'
        if dest.exists():continue
        r=maps[i];baseline_path=None
        if bank.startswith('development-') and (fn is not None or tag=='oracle-clock'):
            for prefix in ('oracle','student-large','student-small','focused'):
                old=HERE/('runs-'+prefix+'-'+bank)/dest.name
                if not old.is_file():continue
                prev=json.loads(old.read_bytes());assert prev['geometry']==r['geometry'];baseline_path=bytes.fromhex(prev['trips']['wave9']['actions']);break
        tr=ride(r,names,fn,baseline_path);tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(dict(index=i,geometry=r['geometry'],tier=r['tier'],family=r['family'],trips=tr),separators=(',',':')));os.replace(tmp,dest)
        if i%12<stride:print(i,{n:t['outcome'] for n,t in tr.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('offset',type=int);p.add_argument('stride',type=int);a=p.parse_args();run(a.bank,['wave9','oracle-zero','oracle-margin','oracle-early','oracle-late','oracle-always'],None,'oracle',a.offset,a.stride)
