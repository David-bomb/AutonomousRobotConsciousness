"""Share only exact, physically identical prefixes across registered deterministic policies."""
import argparse,json
from copy import copy
from collections import defaultdict
from banks import HERE,lines
from physical import env,MOVES,Status
from parent_fuel import wave
from fuel_policy_local import PRESETS,make

def clone(e):
    c=copy(e);c._memory=copy(e._memory);return c
def episode(row,options,start=None,pair=(None,None)):
    traces={n:[bytearray(),[]] for n in options};out={};todo=[(env(row) if start is None else start,pair,list(options))]
    while todo:
        e,h,keys=todo.pop()
        while e.status==Status.RUNNING:
            v=e.view;q=wave().scores(v,h);base=int(q.argmax());groups=defaultdict(list)
            for k in keys:
                rule=options[k];a=base if rule is None else rule.decide(v,h,base);track,changes=traces[k]
                if a!=base:changes.append([len(track),base,a,v.fuel,v.fuel_distance,v.health,v.repair_distance])
                track.append(a);groups[a].append(k)
            h=(v.fuel_distance,v.repair_distance);items=list(groups.items());a,keys=items.pop()
            for b,rest in items:
                other=clone(e);other.step(MOVES[b]);todo.append((other,h,rest))
            e.step(MOVES[a])
        for k in keys:
            path,changes=traces[k];out[k]=dict(outcome=e.status.name,length=len(path),actions=path.hex(),fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs,changes=changes)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['pick','first','second']);p.add_argument('--start',type=int,default=0);p.add_argument('--every',type=int,default=1);p.add_argument('--end',type=int,default=100);p.add_argument('--presets',nargs='*');p.add_argument('--variant',choices=['hard','original']);a=p.parse_args();rows=lines(HERE/(a.bank+'-maps.jsonl'))
    if a.bank=='pick':presets=a.presets or list(PRESETS)
    else:
        cfg=json.loads((HERE/'freeze.json').read_bytes());assert not a.presets and a.variant is None;presets=[cfg['preset']]
    variant=a.variant if a.bank=='pick' else None;prefix='hard-' if variant=='hard' else ''
    options={'parent':None,**{prefix+name+'-'+key:make(name,key,variant) for name in ('ordinary','family') for key in presets}}
    for i in range(a.start,min(a.end,len(rows)),a.every):
        targets={n:HERE/(a.bank+'-'+n)/f'{i:03}.json' for n in options};needed={n:q for n,q in options.items() if not targets[n].exists()}
        if not needed:continue
        for name,d in episode(rows[i],needed).items():
            out=targets[name];out.parent.mkdir(exist_ok=True);d.update(index=i,geometry=rows[i]['geometry']);tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':')));tmp.replace(out)
        if i%10 in (0,1):print(a.bank,i,'policies',len(needed),flush=True)
if __name__=='__main__':main()
