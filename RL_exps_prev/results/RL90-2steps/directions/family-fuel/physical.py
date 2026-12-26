"""Closed-loop period-two episodes with the original stocks; retain all action strings."""
import argparse,json
from pathlib import Path
from banks import HERE,lines
from parent_fuel import MOVES,wave
from maze.environment import Environment,Status
from maze.levels import Level

def env(r):return Environment(Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']])),health_period=2)
def run(row,policy):
    e=env(row);pair=(None,None);actions=bytearray();changes=[]
    while e.status==Status.RUNNING:
        v=e.view;base=int(wave().scores(v,pair).argmax());a=base if policy is None else policy.decide(v,pair,base)
        if a!=base:changes.append([len(actions),base,a,v.fuel,v.fuel_distance,v.health,v.repair_distance])
        actions.append(a);pair=(v.fuel_distance,v.repair_distance);e.step(MOVES[a])
    s=e;return dict(outcome=s.status.name,actions=actions.hex(),length=len(actions),fuel=s.fuel,health=s.health,refuels=s.refuels,repairs=s.repairs,changes=changes)
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['pick','first','second']);p.add_argument('modes',nargs='+');p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=100);p.add_argument('--every',type=int,default=1);a=p.parse_args();rr=lines(HERE/(a.bank+'-maps.jsonl'))
    if a.bank!='pick':assert (HERE/'freeze.json').is_file()
    opts={}
    for n in a.modes:
        if n=='parent':opts[n]=None
        else:
            from fuel_policy_local import make
            model,key=n.split('-',1);opts[n]=make(model,key)
    for i in range(a.start,min(len(rr),a.end),a.every):
        for n,policy in opts.items():
            dest=HERE/f'{a.bank}-{n}';dest.mkdir(exist_ok=True);out=dest/f'{i:03}.json'
            if out.exists():continue
            d=run(rr[i],policy);d.update(index=i,geometry=rr[i]['geometry']);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':')));tmp.replace(out)
        if i%10==0:print(a.bank,i,a.modes,flush=True)
if __name__=='__main__':main()
