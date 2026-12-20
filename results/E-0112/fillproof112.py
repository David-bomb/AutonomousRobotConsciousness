"""M-40 verify completeness, conditional reward and the first altered greedily selected actions."""
from scope112 import *
import cutlist112
import fillwins112 as collect
import numpy as np
from collections import Counter
import torch
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/win-results'/digest(ENTRY)[:10]
S=collect.S
def request(data,known,mask,counts):
    begin=data['base'];end=begin+data['size']-1;actions=data['z']['action'].numpy()
    require(len(begin)==960 and np.array_equal(data['mask'],mask) and
        not known[~mask].any() and np.array_equal(data['table']['raw'][data['table']['mask']],known[data['table']['mask']]),
            'merged labels')
    for key in ('control','missing'):
        require(counts[key]['trials']==data['spec']['control_count' if key=='control' else 'unseen'],'counts')
    terms=known.copy()
    terms[end,actions[end]]=data['table']['targets'][end,actions[end]]
    return terms

def audit(policy):
    data,key=collect.checked(policy);root=collect.folded(policy);disk=BASE/policy
    spec=data['spec'];ident={}
    for part in range(2):
        j=read(root/f'part-{part}.json')
        require(j['registration']==key and sorted(map(int,j['rows']))==spec['partitions'][part]and
                not set(j['rows'])&ident.keys(),'task set')
        ident.update(j['rows'])
    require(sorted(map(int,ident))==spec['selection']==sorted(int(p.stem)for p in (root/'rows').glob('*.json')),'files')
    proof=S.pin(disk,dict(input=key,actor=spec['actor'],arm=policy,scope='Conditional return on the entire finite prefix table. No updated weights.'),
        [ENTRY,collect.ENTRY,collect.audit.ENTRY,collect.audit.mathcheck.HERE,Path(cutlist112.__file__),root/'registration.json',
         root/'part-0.json',root/'part-1.json',collect.CLOSED])
    actual=data['table']['raw'].copy();mask=data['table']['mask'].copy();changes={};seen=set();checks=[]
    stats=dict(control=Counter(),missing=Counter());outcomes=Counter()
    for i,trip in enumerate(data['tapes']):
        ids=data['rows'][i];name_=trip['name']
        b=data['base'][i];area=slice(b,b+data['size'][i]);selected=mask[area]
        j,old_status,a=data['changes'][name_]['first'][1]
        rows=None
        if str(i)in ident:
            path=collect.file_for(root,i)
            require(digest(path)==ident[str(i)],'trace receipt')
            rec=read(path);rows,facts=collect.verify(rec,key,i,data['mask'][area],trip)
            if i in spec['controls']:
                category='control'
                require(not trip['success'] and rec['payload']==collect.oldrow(data,i),'non-empty comparison')
            else:
                category='missing'
                require(trip['success']and not selected.any(),'mixed support')
            counter=stats[category];counter.update(facts);counter.update(maps=1)
            for step,c,t in rows:
                loc=(b+step,c)
                if category=='missing':
                    require(not mask[loc],'observed twice')
                    mask[loc]=True;actual[loc]=t['actual_return']
                else:require(mask[loc] and actual[loc]==np.float32(t['actual_return']),'control target')
                counter.update(trials=1,wins=t['success'],prefix=step,commands=t['steps'],executed=t['steps']-step)
            seen.add(i)
        if j is None:
            require(old_status=='no_change','unchanged')
            outcomes['retained' if trip['success']else'failed']+=1
            continue
        if rows is None:rows=collect.oldrow(data,i)[0]
        matches=[t for step,c,t in rows if (j,a)==(step,c)]
        require(len(matches)==1,'first change coverage')
        alt,=matches
        require(alt['commands'][:j]==trip['commands'][:j] and alt['commands'][j]==str(a)!=trip['commands'][j] and
                np.float32(alt['actual_return'])==actual[b+j,a],'first different command')
        require((old_status=='unknown')==trip['success'],'unknowns must be the old wins')
        collect.forks.check_replay(ids,alt)
        result=('retained'if alt['success']else'lost') if trip['success']else('gained'if alt['success']else'failed')
        outcomes[result]+=1
        changes[name_]=dict(position=j+1,choice=[int(trip['commands'][j]),a],status=[trip['status'],alt['status']],
                         reward=[trip['actual_return'],alt['actual_return']],old_status=old_status,result=result,signature=sha(pack(alt)))
    require(sorted(seen)==spec['selection'] and sum(outcomes.values())==960 and
        outcomes['lost']+outcomes['retained']==len(spec['winning']),'cases')
    targets=request(data,actual,mask,stats)
    require(int(mask.sum())==spec['full_count'] and int(mask.sum())==data['labels']['counts']['alternatives']+spec['unseen'],'partition')
    z=data['z'];arm=collect.TARGETS[policy]
    parent,c,state,_,snapshot=collect.audit.contract('A47',arm);vals=c['inputs']
    require(snapshot==spec['policy'] and S.initial_weights(parent[1]['net'])==spec['actor'],'weights')
    S.setup()
    summary={};by_map={}
    with torch.no_grad():
        ctx=S.shape_context('A47',parent[1]['net'],z,data['table'],vals['units'],vals['rule'],side=vals['source'])
        for phase in ('start','end'):
            q,a,b,r,temp,score=collect.audit.scores(ctx,'A47',state['learned']if phase=='end' else None)
            old=read(collect.audit.OUT/policy/'A47/verified.json')['results'][phase]
            require(S.record(q)==old['logits'] and torch.equal(r.cpu(),torch.from_numpy(data['table']['targets'])),'scores')
            y,_,by=collect.audit.mathcheck.independent(q.cpu().numpy(),a.cpu().numpy(),z['step'].numpy()==0,
                                 z['won'].numpy(),mask,actual,targets,temp,False)
            f=score(q,a,b,torch.from_numpy(targets).cuda(),temp=temp).item()
            require(abs(f-y['known_reward'])<=3e-5 and y['unmeasured_on_win']==y['unmeasured_on_loss']==0,'recomputed score')
            v=y['known_reward'];saved=old['stats']
            require(saved['known_reward']-1e-12<=v<=saved['max_if_all_unknown_win']+1e-12,'absolute bounds')
            summary[phase]=dict(original=saved['optimized'],completed=v,additional=v-saved['known_reward'],f32=f)
            by_map[phase]=by['known_reward']
    paired={}
    for i,trip in enumerate(data['tapes']):
        n=trip['name'];d=float(by_map['end'][i]-by_map['start'][i])
        lo,hi=data['changes'][n]['limits']
        require(lo-1e-11<=d<=hi+1e-11,'single map outside bounds '+n)
        paired[n]=dict(delta=d,original=data['changes'][n]['change'])
    delta=summary['end']['completed']-summary['start']['completed']
    lo,hi=data['known']['bounds'];require(lo-1e-11<=delta<=hi+1e-11,'mean bounds')
    result=dict(registration=proof,panel=data['spec']['cases'],actor=data['spec']['actor'],stats=stats,
        updates=0,alt=int(mask.sum()),recorded=int(data['table']['mask'].sum()),rows=sha(pack(ident)),
        table=sha(actual.astype('<f4').tobytes()),first=outcomes,first_checks=len(changes),scores=summary,delta=delta,
        old_delta=data['known']['known'],bounds=[lo,hi],maps=save(disk/'maps.json',paired),changed_first=save(disk/'choices.json',changes),
        scope='Argmax until first different command then R46. No autonomous A47 rollout or dev selection.')
    print(name(disk),save(disk/'verified.json',result),stats,outcomes,result['old_delta'],delta,flush=True)
if __name__=='__main__':
    def reject(*a,**kw):raise RuntimeError('No updates')
    with patch.object(torch.optim.Adam,'step',reject):
        for p in collect.ORDER:audit(p)
