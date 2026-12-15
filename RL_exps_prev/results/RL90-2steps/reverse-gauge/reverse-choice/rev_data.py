"""One actual reverse versus unmodified W9, with identical ordinary continuation to a true terminal."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse,json,time
from rev_banks import HERE,DATA,FRESH,FIT,VALID,rows,sha,put
import rev_policy as P
import numpy as np
import torch
from hard_data import Board,Environment,Status,level,clone,end,verify,clear
from contact_audit import full_replay
@lru_cache(8)
def source(s,j):return rows(FRESH/f'{"train" if s=="fit" else "valid"}-{j:03}.jsonl')
def step(e,a):
    before=e.view;e.step(P.MOVES[a]);return before.fuel_distance,before.repair_distance
def roll(e,h,cache,first=None):
    aa=bytearray();seen={}
    while e.status is Status.RUNNING:
        k=(e.view,h);physical=(k,e.steps%2)
        if not aa and first is not None:action=first
        else:
            if physical in seen:
                t,ff,rr=seen[physical];cycle=len(aa)-t;repeats=(e.limit-e.steps-1)//cycle
                if repeats:
                    aa.extend(bytes(aa[t:])*repeats);e.steps+=repeats*cycle;e.refuels+=repeats*(e.refuels-ff);e.repairs+=repeats*(e.repairs-rr)
            else:seen[physical]=(len(aa),e.refuels,e.repairs)
            action=cache.get(k)
            if action is None:action=int(P.baseline(e.view,h).argmax());cache[k]=action
        aa.append(action);h=step(e,action)
    return bytes(aa),end(e)
def scan(b,trace):
    ds=[b.distance(b.sites[:2],set()),b.distance(b.sites[2:],set())]
    state=b.origin();previous=None;last=None;available=[];counts=Counter();cells={'joint':set(),'fuel-only':set()}
    for t,a in enumerate(trace):
        p,f,health,_=state
        if previous is not None:
            if previous==p:counts['blocked_last']+=1
            else:
                counts['moved_last']+=1
                if ds[0][p]-ds[0][previous]==1:
                    kind='joint' if ds[1][p]-ds[1][previous]==1 else 'fuel-only'
                    back=P.BACK[last];assert b.edges[p][back]==previous and b.edges[previous][last]==p
                    counts[kind+'_all']+=1
                    if back==a:counts[kind+'_already_back']+=1
                    else:
                        counts[kind+'_disagree']+=1;cells[kind].add(p)
                        item=(t,p,previous,kind,back,a,min(f-ds[0][p],2*health-1-ds[1][p]));available.append(item)
        previous=p;last=a;state,_,status=b.go(state,a)
        assert status=='RUNNING' or t==len(trace)-1
    selected=[];used=set()
    def choose(candidates):
        for item in candidates:
            if item[1] not in used:used.add(item[1]);selected.append(item);return
    for kind in ('joint','fuel-only'):choose(v for v in available if v[3]==kind)
    pool=sorted(available,key=lambda v:(v[3]!='joint',v[6],v[0]))
    while len(selected)<3:
        n=len(selected);choose(pool)
        if len(selected)==n:break
    for k,c in cells.items():counts[k+'_distinct_disagreement_cells']=len(c)
    return counts,sorted(selected),ds
def collect(s,j,i,row):
    e=Environment(level(row),health_period=2);b=Board(row);cache={}
    donor=DATA/'branches'/f'{"val" if s=="val" else "fit" if j<16 else "extension"}-{j:03}-{i:03}.json'
    # Exact registered provenance. Additional shards 060..071 have fresh W9 traces.
    if s=='fit' and 60<=j<=71:donor=None
    if donor is not None:
        old=json.loads(donor.read_bytes());assert old['geometry']==row['geometry'];trace=bytes.fromhex(old['path'])
    else:trace,_=roll(e,(None,None),cache)
    real=full_replay(b,trace);terminal=[real['outcome'],*real['terminal'],real['steps'],real['refuels'],real['repairs']];assert terminal[0]!='RUNNING'
    counts,selected,ds=scan(b,trace);by_t={u[0]:u for u in selected};e.reset();h=(None,None);forks=[];priorpos=None
    for t,a in enumerate(trace):
        v=e.view;cache[(v,h)]=a
        if t in by_t:
            _,p,prev,kind,back,own,_=by_t[t]
            assert tuple(b.pos(p))==e.position and tuple(b.pos(prev))==priorpos and e.moved is True
            assert P.event(v,h)==(kind,back) and a==own and back!=own and int(P.baseline(v,h).argmax())==own
            assert h==(ds[0][prev],ds[1][prev]) and (v.fuel_distance,v.repair_distance)==(ds[0][p],ds[1][p])
            inv=clone(e);step(inv,back)
            assert inv.moved and inv.position==priorpos and (inv.view.fuel_distance,inv.view.repair_distance)==h
            assert v.fuel_distance-inv.view.fuel_distance==1 and (v.repair_distance-inv.view.repair_distance==1)==(kind=='joint')
            ft=P.features(v,h,back,own,P.baseline(v,h));assert np.isfinite(ft).all()
            forks.append((clone(e),h,dict(step=t,position=e.position,previous_position=priorpos,executed_last=P.MOVES.index(v.last_move),moved=bool(v.moved),readings=[v.fuel_distance,v.repair_distance],previous_readings=h,reverse_readings=[inv.view.fuel_distance,inv.view.repair_distance],reverse_position=inv.position,reverse_terminal_after_one=end(inv),kind=kind,W9=own,reverse=back,fuel=e.fuel,health=e.health,features=ft.astype(float).tolist(),low_stock=P.low_stock(v))))
        priorpos=e.position;h=step(e,a)
    assert end(e)==terminal
    output=[]
    for root,h,rec in forks:
        tail,alt=roll(root,h,cache,rec['reverse']);assert tail[0]==rec['reverse']
        verify(b,trace[:rec['step']]+tail,alt);rec['reverse_suffix']=tail.hex();rec['terminal_reverse']=alt;rec['terminal_W9']=terminal
        rec['reward_change']=int(alt[0]=='SUCCESS')-int(terminal[0]=='SUCCESS');output.append(rec)
    P.baseline.cache_clear();P.known_goals.cache_clear();clear()
    return dict(split=s,shard=j,index=i,geometry=row['geometry'],tier=row['tier'],baseline_source=donor.name if donor else 'fresh W9',baseline=trace.hex(),terminal=terminal,counts=counts,states=output)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=('fit','val'));ap.add_argument('lane',type=int);ap.add_argument('lanes',type=int);a=ap.parse_args()
    torch.set_num_threads(1);dest=HERE/'branches';dest.mkdir(exist_ok=True);start=time.monotonic();n=0
    for j in FIT if a.split=='fit' else VALID:
        for u in range(25):
            for t in range(4):
                if (u+t)%a.lanes!=a.lane:continue
                i=25*t+u;f=dest/f'{a.split}-{j:03}-{i:03}.json'
                if f.exists():continue
                case=collect(a.split,j,i,source(a.split,j)[i]);put(f,case);n+=1
                if n==1 or n%30==0:print(a.split,a.lane,n,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
