"""Full stock W9 continuations after forcing each distinct legal destination."""
from functools import lru_cache
import argparse,json,os,time
from pathlib import Path
from datetime import datetime,timezone
from hard_banks import HERE,FRESH,DELAY,rows,put,sha
import hard_policy as P
import numpy as np
import torch
from contact_data import level,clone
from contact_audit import Board,full_replay
from maze.environment import Environment,Status
from maze.grid import destination
from seq_features import clear
@lru_cache(8)
def source_rows(s,j):return rows(FRESH/f'{s}-{j:03}.jsonl')
def step(e,a):
    v=e.view;e.step(P.MOVES[a]);return v.fuel_distance,v.repair_distance
def end(e):return [e.status.name,*e.position,e.fuel,e.health,e.steps,e.refuels,e.repairs]
def run(e,h,lookup,path=None,forced=None,hook=None):
    moves=bytearray();seen={};cacheable=forced is None
    while e.status is Status.RUNNING:
        v=e.view;t=e.steps;key=(v,h);ck=(key,t%2)
        if hook is not None:hook(e,h,moves)
        if not moves and forced is not None:a=forced
        elif path is not None:a=path[len(moves)]
        elif (a:=lookup.get(key)) is None:a=int(P.prior.reference(v,h).argmax())
        if cacheable or moves:lookup[key]=a
        if ck in seen and hook is None:
            idx,ff,rr=seen[ck];period=len(moves)-idx
            rep=(e.limit-e.steps-1)//period if period else 0
            if rep:
                segment=bytes(moves[idx:]);moves.extend(segment*rep);e.steps+=rep*period
                e.refuels+=rep*(e.refuels-ff);e.repairs+=rep*(e.repairs-rr)
        elif cacheable or moves:seen[ck]=(len(moves),e.refuels,e.repairs)
        moves.append(a);h=step(e,a)
    if path is not None:assert bytes(moves)==path
    return bytes(moves),end(e)
def verify(board,moves,terminal):
    x=full_replay(board,moves);assert [x['outcome'],*x['terminal'],x['steps'],x['refuels'],x['repairs']]==terminal
def collect(r,src,actor=None):
    b=Board(r);lookup={};e=Environment(level(r),health_period=2);forks=[]
    old=json.loads(src.read_bytes()) if src and src.exists() else None
    if old:assert old['geometry']==r['geometry']
    thresholds=(0,4,10);last=-3
    def consider(env,pair,path):
        nonlocal last
        if len(forks)>=3 or env.steps>=28 or env.steps<max(thresholds[len(forks)],last+3) or not P.in_scope(env.view):return
        v=env.view;mask=np.array([destination(v.window,(1,1),m) is not None for m in P.MOVES])
        if mask.sum()<2:return
        if actor is not None and len(forks)==0 and int(actor(v,pair))==int(P.prior.reference(v,pair).argmax()):return
        forks.append((clone(env),pair,bytes(path)));last=env.steps
    if actor is None:
        trace,terminal=run(e,(None,None),lookup,bytes.fromhex(old['actions']) if old else None,hook=consider)
        if old:assert terminal[0]==old['outcome']
    else:
        h=(None,None);aa=bytearray()
        while e.status is Status.RUNNING:
            consider(e,h,aa);v=e.view;a=int(actor(v,h));aa.append(a);h=step(e,a)
        trace,terminal=bytes(aa),end(e)
    verify(b,trace,terminal)
    arrays={k:[] for k in ('X','mask','proof','win','own')};states=[]
    for root,h,prefix in forks:
        v=root.view;x,m,p,q,o=P.public(v,h);aa={}
        if actor is None:assert trace[len(prefix)]==o
        wins=np.zeros(8,np.float32)
        for a in np.flatnonzero(m).tolist():
            if actor is None and a==o:acts,t=trace[len(prefix):],terminal
            else:acts,t=run(clone(root),h,lookup,forced=a)
            assert acts[0]==a;verify(b,prefix+acts,t);wins[a]=(t[0]=='SUCCESS')
            aa[str(a)]={'actions':acts.hex(),'terminal':t}
        for k,val in zip(arrays,(x.astype(np.float16),m,p,wins,o)):arrays[k].append(val)
        states.append(dict(step=root.steps,prefix=prefix.hex(),position=root.position,previous=h,W9=o,actions=aa))
    clear();P.public.cache_clear()
    return dict(geometry=r['geometry'],tier=r['tier'],path=trace.hex(),terminal=terminal,states=states),arrays
def jobs(mode):
    if mode=='pilot':
        quotas={t:0 for t in range(4)};out=[]
        for j in range(2):
            for u in range(25):
                for t in (3,(25*j+u)%3):
                    if (t==3 and quotas[t]>=32) or (t!=3 and sum(quotas[v] for v in range(3))>=32):continue
                    quotas[t]+=1;out.append(('fit',j,u+25*t))
        return out
    if mode=='student':return [('student',j,i+25*t) for j in (16,17) for i in range(25) for t in range(4)]
    if mode=='extension':shards=[19+6*j for j in range(24)]
    else:shards=range(16 if mode=='fit' else 8)
    return [(mode,j,i+25*t) for j in shards for i in range(25) for t in range(4)]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('lane',type=int);ap.add_argument('lanes',type=int)
    ap.add_argument('--reproduce-registered',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);out=HERE/'branches';out.mkdir(exist_ok=True);started=time.monotonic();actor=None
    if args.mode=='student':
        c=P.load((HERE/'provisional.pt').read_bytes())
        def actor(v,h):return (P.scores(P.estimate(c.models,v,h),c.gate) if P.in_scope(v) else P.prior.reference(v,h)).argmax()
    full=jobs(args.mode)
    if args.reproduce_registered:
        assert args.mode=='extension'
        registered=json.loads((HERE/'physical-budget-v2.json').read_bytes())['extension_shards']
        full=[job for job in full if job[1] in registered]
    if args.mode=='fit':
        pilot=set(jobs('pilot'));full=[v for v in full if v not in pilot]
    assigned=full[args.lane::args.lanes] if args.mode=='pilot' else [v for j,v in enumerate(full) if (j//4+j%4)%args.lanes==args.lane]
    for k,(mode,j,i) in enumerate(assigned):
        if mode=='extension' and not args.reproduce_registered and datetime.now(timezone.utc)>=datetime(2026,11,28,11,15,tzinfo=timezone.utc):
            break
        dest=out/f'{mode}-{j:03}-{i:03}.json'
        if dest.exists():continue
        split='valid' if mode=='val' else 'train';r=source_rows(split,j)[i]
        src=DELAY/'onpolicy'/f'{j:03}-{i:03}.json' if mode=='fit' else None
        rec,arrays=collect(r,src,actor);npz=dest.with_suffix('.npz')
        with npz.open('wb') as f:np.savez_compressed(f,**{x:np.array(y) for x,y in arrays.items()})
        rec['tensors']=sha(npz);put(dest,rec)
        if k%25==0:print(args.mode,args.lane,k,round(time.monotonic()-started,2),flush=True)
if __name__=='__main__':main()
