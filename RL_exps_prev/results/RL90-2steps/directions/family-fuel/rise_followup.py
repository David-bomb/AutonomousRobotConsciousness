"""Exploratory training-source follow-up. A feared plateau and a predicted move away from F are separated."""
import argparse,json,random
from collections import Counter,defaultdict
from functools import lru_cache
from banks import HERE,SOURCE,lines,save,digest
from parent_fuel import torch
from fuel_policy_local import encoded,expert,feasibility,np
from paired_routes import episode,clone
from physical import env,MOVES
from measure import summary
PRE={'one55':(1,.55,.66),'one78':(1,.78,.72),'one93':(1,.93,.75),'three70':(3,.70,.73),'three87':(3,.87,.78),'five91':(5,.91,.8)}
@lru_cache(8192)
@torch.inference_mode()
def all_scores(name,v,h):
    z,p,g,a,perm=encoded(v,h);scores,_,_=expert(name)(z,p,g,a);return scores[0].exp().numpy()[perm]
class Rise:
    def __init__(self,name,config):self.name=name;self.config=config
    def decide(self,v,h,base):
        gap,up,down=self.config;df=v.fuel_distance
        if not df or not 0<=v.fuel-df<=gap or 2*v.health-1<df or 2*v.health-1-v.repair_distance<2:return base
        allowed,cert,lowgoal=feasibility(v,h)
        if cert or not allowed.any() or lowgoal+max(3,df//3)<=v.fuel:return base
        prob=all_scores(self.name,v,h);away=prob[base,2];possible=prob[:,0].copy()
        if v.moved and h[0] is not None:
            dx,dy=v.last_move.value;back=next(j for j,m in enumerate(MOVES) if m.value==(-dx,-dy));possible[back]=float(h[0]<df)
            if base==back:away=float(h[0]>df)
        new=int(np.argmax(np.where(allowed,possible,-2.)))
        return new if away>=up and possible[new]>=down and possible[new]-possible[base]>=.30 else base
def register():
    src=lines(SOURCE);taken=set(json.loads((HERE/'source-starts-registration.json').read_bytes())['indices']);rr=random.Random(891132723);ids=sorted(i for tier in ['H1','H2','H3','H4'] for i in rr.sample([j for j in range(10000,10800) if j not in taken and src[j]['tier']==tier],50));assert not taken&set(ids)
    save(HERE/'rise-registration.json',dict(separate_from_frozen_release=digest(HERE/'freeze.json'),reason='On pick, all six losses of ordinary-narrow had a true plateau under wave9 while its single rescue had a true increase. This follow-up was defined after those pick outcomes.',presets=PRE,choice='maximize sum of rescues - 2 * losses across both arms, then weaker score, more physically changed paths, fixed list order',source_indices=ids,geometries=[src[i]['geometry'] for i in ids],no_primary_holdout=True));print('rise registered',len(ids),flush=True)
def cached_pick(row,base,options):
    # On the saved parent prefix the deterministic parent action is already known.
    # Branches always resume the frozen ordinary controller on the physically updated observations.
    e=env(row);h=(None,None);aa=bytes.fromhex(base['actions']);pending=dict(options);out={};branches=[]
    for t,b in enumerate(aa):
        if not pending:break
        v=e.view;groups=defaultdict(dict)
        for n,policy in list(pending.items()):
            a=policy.decide(v,h,b)
            if a!=b:groups[a][n]=pending.pop(n)
        for a,group in groups.items():
            c=clone(e);c.step(MOVES[a]);branches.append((t,b,a,c,(v.fuel_distance,v.repair_distance),[t,b,a,v.fuel,v.fuel_distance,v.health,v.repair_distance],group))
        h=(v.fuel_distance,v.repair_distance);e.step(MOVES[b])
    for n in pending:out[n]=base
    for t,b,a,c,h,edit,group in branches:
        for n,z in episode(row,group,c,h).items():
            z['actions']=(aa[:t]+bytes([a])).hex()+z['actions'];z['length']+=t+1;z['changes']=[edit,*[[v[0]+t+1,*v[1:]] for v in z['changes']]];out[n]=z
    return {'parent':base,**out}
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','pick','lock','check','sum']);p.add_argument('--start',type=int,default=0);p.add_argument('--every',type=int,default=1);a=p.parse_args()
    if a.stage=='register':return register()
    reg=json.loads((HERE/'rise-registration.json').read_bytes());pick=a.stage in ('pick','lock');ids=list(range(100)) if pick else reg['source_indices'];data=lines(HERE/'pick-maps.jsonl') if pick else lines(SOURCE);out=HERE/('rise-pick' if pick else 'rise-check');out.mkdir(exist_ok=True);keys=list(PRE) if pick else [json.loads((HERE/'rise-freeze.json').read_bytes())['preset']];options={n+'-'+k:Rise(n,PRE[k]) for n in ('ordinary','family') for k in keys}
    if a.stage in ('lock','sum'):
        rows=[json.loads((out/f'{i:05}.json').read_bytes()) for i in ids];path=HERE/(out.name+'-routes.jsonl');path.write_text(''.join(json.dumps(q,separators=(',',':'))+'\n' for q in rows),encoding='utf8',newline='\n');ss={n:summary([r['trips'][n] for r in rows],[r['trips']['parent'] for r in rows]) for n in ['parent',*options]};save(HERE/(out.name+'-summary.json'),dict(arms=ss,routes=digest(path)))
        if a.stage=='lock':
            def rank(k):
                pair=[ss[n+'-'+k] for n in ('ordinary','family')];v=[len(z['rescued'])-2*len(z['lost']) for z in pair];return sum(v),min(v),sum(len(z['changed']) for z in pair)
            key=max(keys,key=rank);save(HERE/'rise-freeze.json',dict(preset=key,source=digest(HERE/'rise-registration.json'),code=digest(HERE/'rise_followup.py'),original=digest(HERE/'freeze.json'),rankings={k:rank(k) for k in keys}));print('rise lock',key,flush=True)
        print(out.name,[(n,z['success']) for n,z in ss.items()],flush=True);return
    prior=lines(HERE/'pick-routes.jsonl') if pick else None
    for pos in range(a.start,len(ids),a.every):
        i=ids[pos];r=data[i];path=out/f'{i:05}.json'
        if path.exists():continue
        if not pick:assert r['geometry']==reg['geometries'][pos]
        trips=cached_pick(r,prior[i]['trips']['parent'],options) if pick else episode(r,{'parent':None,**options});path.write_text(json.dumps(dict(index=i,geometry=r['geometry'],tier=r['tier'],trips=trips),separators=(',',':')))
        if pos%25==0:print(out.name,pos,flush=True)
if __name__=='__main__':main()
