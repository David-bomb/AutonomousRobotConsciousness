"""Share the independently saved deterministic wave9 action on its exact physical prefix."""
import argparse,json
from collections import defaultdict
from banks import HERE,SOURCE,lines,save
from data import logs
from physical import env,MOVES,Status
from paired_routes import episode,clone
from fuel_policy_local import make
def branch(row,e,h,known,policies):
    pending=dict(policies);branches=[]
    for t,b in enumerate(known):
        assert e.status==Status.RUNNING;v=e.view;groups=defaultdict(dict)
        for name,rule in list(pending.items()):
            a=rule.decide(v,h,b)
            if a!=b:groups[a][name]=pending.pop(name)
        h=(v.fuel_distance,v.repair_distance)
        for a,group in groups.items():
            other=clone(e);other.step(MOVES[a]);branches.append((t,a,other,h,[t,b,a,v.fuel,v.fuel_distance,v.health,v.repair_distance],group))
        e.step(MOVES[b])
    assert e.status!=Status.RUNNING;base=dict(outcome=e.status.name,length=len(known),actions=known.hex(),fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs,changes=[]);out={'parent':base,**{n:base for n in pending}}
    for t,a,other,h,edit,g in branches:
        for n,d in episode(row,g,other,h).items():
            d['actions']=(known[:t]+bytes([a])).hex()+d['actions'];d['length']+=t+1;d['changes']=[edit,*[[z[0]+t+1,*z[1:]] for z in d['changes']]];out[n]=d
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--min',type=int,default=40);p.add_argument('--check',nargs='*',type=int,default=[0,1,10]);a=p.parse_args();cohort=json.loads((HERE/'critical-cohort.json').read_bytes());rows=lines(SOURCE);source=logs();out=HERE/'critical-physical';out.mkdir(exist_ok=True);preset=json.loads((HERE/'freeze.json').read_bytes())['preset'];policies={n:make(n,preset) for n in ('ordinary','family')};verified=[]
    def run(k):
        pack=[]
        for z in cohort[k]:
            i=z['index'];s=z['step'];r=rows[i];e=env(r);h=None,None;aa=bytes.fromhex(source[i]['base']['actions']);
            for b in aa[:s]:h=e.view.fuel_distance,e.view.repair_distance;e.step(MOVES[b])
            routes=branch(r,e,h,aa[s:],policies);assert routes['parent']['outcome']==source[i]['base']['outcome'];pack.append(dict(index=i,geometry=r['geometry'],step=s,routes=routes))
        return pack
    for k in a.check:
        assert run(k)==json.loads((out/f'{k:03}.json').read_bytes());verified.append(k)
    save(HERE/'prefix-cache-audit.json',dict(paired_cases=verified,matched_full_scores_and_actions=True));print('prefix identity',verified,flush=True)
    for k in reversed(range(a.min,len(cohort))):
        path=out/f'{k:03}.json'
        if path.exists():continue
        pack=run(k);tmp=path.with_suffix('.cached-partial');tmp.write_text(json.dumps(pack,separators=(',',':')));tmp.replace(path)
        if k%20==0:print('cached critical',k,flush=True)
if __name__=='__main__':main()
