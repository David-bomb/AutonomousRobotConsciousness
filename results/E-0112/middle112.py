"""H-04. Identify intermediate policies that agree on complete stored public prefixes of a change in outcome.
No optimizer, planner, environment calls or counterfactual continuation. Both encodings and two devices.
"""
from scope112 import *
import cutlist112
import encodercheck112 as enc,shape112 as source
import torch
from collections import Counter
import itertools
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/intermediate-actions'/digest(ENTRY)[:10]
CASES={'T46':('T46','A47'),'A47':('A47','S47'),'S47':('S47','W48'),'N49':('W48','E50')}
def features(k,arm):
    original,tapes,stats=source.view_data(k,arm)
    alt=source.canonical(k,arm)[0] if k in ('A47','S47','W48') else original
    require(len(tapes)==960 and all('train'in t['name']for t in tapes)and
        torch.equal(original['action'],alt['action'])and torch.equal(original['q'].argmax(1),alt['q'].argmax(1)),'action')
    return original,alt,tapes,stats
def probe(actor,net,side,who):
    x,y,tapes,m=features(side,who)
    n=source.initial_weights(net)
    require(m['parent']==source.initial_weights(source.source_receipt(source.pathspec(source.PV[side]),who)[1]['net']),'actor')
    native=x['action']
    results={}
    for device,model in [('cpu',source.act.cpu_policy(net)),('cuda',source.act.cuda_policy(net))]:
        for provider,v in enumerate([x,y] if x is not y else [x]):
            block=v['head'].to(device)
            results[device+str(provider)]=model.head(block).argmax(1).cpu()
    all_actions=torch.stack(list(results.values()))
    ambiguous=(all_actions!=all_actions[:1]).any(0)
    if n==m['parent']:require(torch.equal(results['cpu0'],native),'reference mismatch')
    starts=torch.where(x['step']==0)[0].tolist()
    require(len(starts)==960,'cardinality')
    info=[]
    for i,(l,r) in enumerate(zip(starts,starts[1:]+[len(native)],strict=True)):
        target=tapes[i];changed=torch.where(native[l:r]!=results['cpu0'][l:r])[0]
        step=None if not len(changed)else int(changed[0])
        require(target['commands'][:r-l]==''.join(map(str,native[l:r].tolist())) and
                (r-l==target['steps'] or not target['success']),'real prefix')
        info.append(dict(first=None if step is None else step+1,rows=r-l,ambiguous=bool(ambiguous[l:r].any()),
           won=target['success'],prediction=None if step is None else int(results['cpu0'][l+step])))
    return dict(results=info,teacher=m['parent'],observed=m['tape'],counts=int((native!=results['cpu0']).sum()),
                ambiguity=int(ambiguous.sum()),predictions={d:source.fingerprint(z)for d,z in results.items()}),tapes
@torch.inference_mode()
def one(case,arm):
    left,right=CASES[case];before,after=source.PV[left],source.PV[right]
    middle=([case]if case!='N49'else['W48','N49'])
    order=[before,*middle,after]
    values={};nets={}
    for k in order:
        t=source.source_receipt(source.pathspec(k),arm)
        require(source.receipt(t[0])==source.pair_input(source.pathspec(k)),'binding '+k)
        nets[k]=t[1]['net'];enc.same(enc.projection(nets[before]),enc.projection(nets[k]))
        values[k]=source.initial_weights(nets[k])
    baseline=Counter();evidence={};actors={}
    observed=probe(before,nets[before],left,arm)[0]
    endpoint=probe(after,nets[after],right,arm)[0]
    require(not observed['counts'] and not endpoint['counts'],'wrong base')
    for actor in middle:
        old,x=probe(actor,nets[actor],left,arm);new,y=probe(actor,nets[actor],right,arm)
        records={};d=Counter()
        for i,(a,b)in enumerate(zip(x,y,strict=True)):
            require(a['name']==b['name'],'order')
            category=('won' if a['success']else'lost')+'_'+('won' if b['success']else'lost')
            if actor==middle[0]:
                baseline.update(before=a['success'],after=b['success'],same=a==b,first=a['commands'][0]!=b['commands'][0],**{category:1})
            on_a=old['results'][i];on_b=new['results'][i]
            same=not on_a['first'];other=not on_b['first']
            typ='ambiguous' if on_a['ambiguous']or on_b['ambiguous']or observed['results'][i]['ambiguous'] or endpoint['results'][i]['ambiguous'] else (
               'both'if same and other and a==b else 'conflict'if same and other else 'before'if same else 'after'if other else 'neither')
            d[category+'/'+typ]+=1
            if a!=b or typ!='both':
                records[a['name']]=dict(gain=b['success']-a['success'],kind=typ,before=on_a,after=on_b,
                    first_different=next((j+1 for j,(u,v)in enumerate(zip(a['commands'],b['commands']))if u!=v),None))
        evidence[actor]=records
        actors[actor]=dict(summary=d,panels=[{k:v for k,v in q.items()if k!='results'}for q in (old,new)])
    return dict(actors=actors,source=values,scope=[left,right],baseline=baseline,detail=evidence)
def run(case):
    source.setup()
    left,right=CASES[case];p=BASE/case
    files=[ENTRY,enc.ENTRY,Path(source.__file__),Path(cutlist112.__file__),X/'liveviews112.py',X/'reencode112.py']
    for k in (left,right):
        files.append(source.profile_base(k,False)/'verified.json')
        if k in ('A47','S47','W48'):files.append(source.encroot(k,False)/'verified.json')
    for k in [source.PV[left],case,source.PV[right]]+(['W48']if case=='N49'else[]):files.append(source.WAY/k/'verified.json')
    reg=source.pin(p,dict(scope='Fixed head on already recorded first visits on 960 train maps only. No path extrapolation after a change.',
       phase=case,devices=['strict cuda','cpu'],variants=['live traversal','native canonical order when available']),files)
    def deny(*args,**kw):raise RuntimeError('No steps in this audit')
    with patch.object(source.course.CourseRide,'step',deny),patch.object(torch.optim.Adam,'step',deny):
        a,b=[one(case,s)for s in 'AB']
    require(a==b,'not paired')
    h=save(p/'by-map.json',a.pop('detail'))
    print(name(p),save(p/'verified.json',dict(registration=reg,data=h,**a)),a['baseline'],
        {n:{k:v for k,v in q['summary'].items()if k.startswith(('won_lost','lost_won'))}for n,q in a['actors'].items()},flush=True)
if __name__=='__main__':
    for code in sys.argv[1:]:run(code)
