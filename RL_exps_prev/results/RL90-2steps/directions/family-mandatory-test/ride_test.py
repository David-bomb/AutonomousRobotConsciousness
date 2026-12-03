"""Real period-two paired full episodes sharing exactly identical ordinary prefixes."""
import argparse,json,sys
from collections import defaultdict
from copy import copy
from register_test import HERE,DIP,lines
from mandatory_policy import PRE,scores,action
sys.path.insert(0,str(DIP))
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
MOVES=tuple(Move)
def env(r):return Environment(Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']])),health_period=2)
def clone(e):c=copy(e);c._memory=copy(e._memory);return c
def episode(row,arms,start=None,pair=(None,None)):
    trace={n:[bytearray(),[]] for n in arms};done={};todo=[(env(row) if start is None else start,pair,list(arms))]
    while todo:
        e,h,names=todo.pop()
        while e.status==Status.RUNNING:
            v=e.view;q=scores(v,h);b=int(q.argmax());groups=defaultdict(list)
            for n in names:
                name,key=arms[n];a=action(name,key,v,h,q);aa,ed=trace[n]
                if a!=b:ed.append([len(aa),b,a,v.fuel,v.fuel_distance,v.health,v.repair_distance]);
                aa.append(a);groups[a].append(n)
            h=(v.fuel_distance,v.repair_distance);items=list(groups.items());a,names=items.pop()
            for j,others in items:
                c=clone(e);c.step(MOVES[j]);todo.append((c,h,others))
            e.step(MOVES[a])
        for n in names:
            aa,ed=trace[n];done[n]=dict(outcome=e.status.name,length=len(aa),actions=aa.hex(),changes=ed,fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs)
    return done
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['pick','first','second']);p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args();rr=lines(HERE/(a.bank+'-maps.jsonl'));out=HERE/('runs-'+a.bank);out.mkdir(exist_ok=True);keys=list(PRE) if a.bank=='pick' else [json.loads((HERE/'freeze.json').read_bytes())['preset']];arms={k:(k,None) for k in ('parent','previous','proof')};arms.update({n+'-'+k:(n,k) for n in ('ordinary','family') for k in keys})
    for i in range(a.offset,len(rr),a.stride):
        p=out/f'{i:03}.json';
        if p.exists():continue
        r=rr[i];t=episode(r,arms);tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(dict(index=i,geometry=r['geometry'],tier=r['tier'],family=r['family'],trips=t),separators=(',',':')));tmp.replace(p)
        if i%15 in (0,1):print(a.bank,i,flush=True)
if __name__=='__main__':main()
