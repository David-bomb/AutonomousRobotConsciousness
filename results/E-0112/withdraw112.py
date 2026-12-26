"""H-20/H-26. Change the winning witness while holding the other 707 trajectories and both S37 actors fixed.
Reconstruct draws in memory. Never register the counterfactual as an actual training run.
"""
from scope112 import *
import cutlist112
import turnread112 as route, turnreview112 as review, turnguide112 as lab
import bankledger112 as coverage, excluded112, quotaeffect112, side112 as side, numpy as np
from collections import Counter,defaultdict
import io
ENTRY=Path(__file__);BASE=X/'checks/donor-exclusion'/digest(ENTRY)[:10]
OLD=coverage.BASE;ROOT=X/'students/S38';EV=review.HOME
SUB={'endpoint':excluded112.AFFECT,'suffix':quotaeffect112.NEW}
RULE='Keep A and B actors and other proposals fixed. Recompute all changed witnesses without endpoint, without suffix and without both. Same 2048 jumps. No update, no dev.'
def plan():
    receipts=[ENTRY,Path(cutlist112.__file__),review.ENTRY,lab.ENTRY,Path(lab.first.__file__),route.ENTRY,route.LOC,
        coverage.ENTRY,OLD/'verified.json',OLD/'exclusions.json',review.BASE/'verified.json',EV/'verified.json',EV/'registration.json',
        ROOT/'verified.json',ROOT/'registration.json',route.BASE/'sample.json',route.BASE/'issued.json',side.shelf()/'eligibility.json',
        *[p/'verified.json'for p in SUB.values()]]
    cert=read(OLD/'verified.json')
    require(all(digest(D/n)==sig for n,sig in cert['inputs'].items())and cert['variants']==digest(OLD/'exclusions.json'),'bound alternate results')
    c=read(ROOT/'registration.json')['spec']
    require(c['sites']==[16,64,128,512,2048]and c['batch']==96 and c['seed']==95002,'registered settings')
    require(read(ROOT/'verified.json')['registration']==digest(ROOT/'registration.json'),'student')
    require(read(EV/'verified.json')['result']==c['side'] and read(EV/'verified.json')['gate'],'injected cohort')
    spec=dict(purpose=RULE,inputs={name(p):digest(p) for p in receipts},rules=dict(seed=95002,student_steps=2048,helpful=16,protective=8,base=128))
    return spec
def columns(z):
    return [sha(b''.join(np.asarray(z[k][j]).tobytes()for k in lab.NAMES))for j in range(8)]
def setting(s):
    first=side.own_graduate('S37')
    model=side.mknet(side.source_receipt(first,s)[1]['net'])
    second=side.own_teacher('second',s)[0]
    spec=read(EV/'registration.json')['spec']['teacher']
    require(side.pair_input(first)==spec['actor'] and digest(second/'result.json')==spec['second'],'sealed actor and labels')
    rows={r['task_id']:r for r in review.motion.curriculum()['family']['native']}
    approved=read(side.shelf()/'eligibility.json')
    def require_file(path,h):
        require(digest(path)==h,'native origin')
        return path
    return dict(rows=rows,actor=model,e=side.pair_env(),K=second.parent.parent,which=s,filesame=require_file,
        labels=read(second/'result.json')['files'],cert=set(approved['shapes']),pilot=set(approved['pilot']))
def mini(z,task):
    return {k:z[k]for k in ('task','step','family','helpful')}if 'task'in z else dict(task=task,step=z['step'],family=z['family'],helpful=z['helpful'])
def rebuild(ctx,key,alt,source,details):
    row=ctx['rows'][key];actor=ctx['actor']
    require('train'in row['name'] and row['task_id']==key,'training only')
    meta=details[key]
    base=read(review.twin('corridor/tasks/'+key+'.json',meta['reference']))
    before=review.corr.narrow(review.motion.Arena(row),source['record'])
    after=review.corr.narrow(review.motion.Arena(row),alt['record'])
    require(review.service.shape(before)==base['narrow_geometry'],'original identity')
    shape=review.service.shape(after)
    if shape in ctx['cert']:
        require(before==after and not base.get('withheld') and meta['chosen']=='corridor','approved input must be identical')
        return dict(author='corridor',original=True,shape=shape)
    prior=dict(parent=key,narrow_geometry=shape,withheld=True)
    ctx['pool']={key:alt}
    a,az=lab.first.one(key,ctx,prior)
    x,y=lab.as_native(row,ctx['e'],actor,review.service.shape)
    b,bz=lab.fork(row,ctx,prior,a['original'],y)
    if 'rides' in meta:
        require(dict(rotated=x,native=y)==read(review.twin('proposals/'+key+'.json',meta['rides'])),'policy projection')
    review.greedy(row,a['original'],actor)
    for result,mat,proposal in [(a,az,alt['record']),(b,bz,y)]:
        review.check_fork(dict(result,file=True)if mat is not None else result,proposal)
        if 'counterfactual'in result:review.greedy(row,result['counterfactual'],actor,{result['step']})
        if mat is not None:
            data=io.BytesIO();np.savez(data,**mat);data.seek(0)
            require(columns(review.verify_pair(row,result,data,actor))==columns(mat),'tensor identity')
    v,z,author=(b,bz,'rotation')if bz is not None and az is None else(a,az,'direct')
    proof=dict(author=author,shape=shape,original=False,baseline=sha(pack(a['original'])),route=sha(pack(alt['record'])),first=a,rotated=b)
    if z is not None:
        proof.update(label=mini(v,key),columns=columns(z),actions=[v['winner'],v['loser']])
    return proof
def contrast(original,choices,p):
    current=original.copy()
    cases={}
    for t,rec in choices.items():
        old=original.get(t);new=old
        if not rec['original']:
            new={k:rec[k]for k in ('label','columns','author','actions')} if 'label'in rec else None
        if new:current[t]=new
        else:current.pop(t,None)
        same=lambda k: (old or{}).get(k)==(new or{}).get(k)
        cases[t]=dict(actual=old,proposed=new,same_label=same('label'),same_actions=same('actions'),same_author=same('author'),same_tensor=same('columns'))
    rows=[current[k]['label']for k in sorted(current)]
    gate=lab.verdict(rows,p)
    return dict(cases=cases,rows=rows,admission=gate),current
def table(parents):
    out=[]
    for sign in (True,False):
        freq=defaultdict(list)
        for i,r in enumerate(parents):
            if r['helpful']==sign:freq[r['family']].append(i)
        out.append([freq[k]for k in sorted(freq)])
    require(all(out),'empty class')
    return out
def generate(rng,t):
    g=np.random.Generator(rng.bit_generator.jumped())
    ix=[]
    for a,n in zip(t,(16,8),strict=True):
        for f in g.integers(len(a),size=n):
            tasks=a[f]
            ix.append([int(tasks[g.integers(len(tasks))]),int(g.integers(8))])
    return ix
def issue(original,records,spec):
    registered=read(ROOT/'verified.json')
    rng,draw,bank,_,parents=route.link()[0]('S38',spec)
    require([original[t]['label'] for t in sorted(original)]==parents,'actual labels')
    phases={'actual':(parents,original)}
    for k,(detail,choice) in records.items():
        if detail['admission']['gate']:phases[k]=(detail['rows'],choice)
    bins={k:table(v[0])for k,v in phases.items()};outputs={k:[]for k in phases}
    n=0
    for end in spec['sites']:
        part=[]
        while n<end:
            ix=draw();part.append(ix.copy())
            for k,levels in bins.items():
                sample=generate(rng,levels);outputs[k].extend(sample)
                if k=='actual':require([bank['offset']+8*u+w for u,w in sample]==ix[72:].tolist(),'consumed draw')
            n+=1
        require(sha(np.array(part,dtype='<i8').tobytes())==registered['outcomes'][f'S38-{end}']['stats']['draw_hash'],'old batch')
    def key(k,q):
        i,j=q;rows,meta=phases[k];t=rows[i]['task']
        return t,j,meta[t]['columns'][j]
    result={}
    actual=[key('actual',q)for q in outputs['actual']]
    require(len(actual)==49152,'volume')
    for k,out in outputs.items():
        o=[key(k,q)for q in out]
        pairs=list(zip(actual,o,strict=True))
        result[k]=dict(address_changes=sum(x!=y for x,y in zip(outputs['actual'],out,strict=True)),
            task_changes=sum(x[0]!=y[0]for x,y in pairs),view_changes=sum(x[1]!=y[1]for x,y in pairs),
            different_inputs=sum(x[2]!=y[2]for x,y in pairs),
            per_task=Counter(x[0]for x in o),stream=save(BASE/(k+'-stream.json'),out))
    require(result['actual']['per_task']==read(route.learner.OUT/'S38-addresses.json')['side'],'observed counts')
    return result
def run():
    reg=BASE/'plan.json';require(read(reg)==plan(),'register plan before evaluation')
    side.torch.set_num_threads(1)
    source=coverage.authors.training('inventory')['best']
    changes=read(OLD/'exclusions.json')
    require(set(changes)==set(SUB) and not set(changes['suffix'])&set(changes['endpoint']),'isolated cases')
    data=read(review.twin('result.json',read(EV/'verified.json')['result']))
    steps=read(review.twin('comparison.json',data['comparison']))['steps']
    with np.load(review.twin('native-states.npz',data['file']),allow_pickle=False)as arr:
        feed={k:arr[k]for k in lab.NAMES}
    current={}
    for i,rec in enumerate(data['parents']):
        t=rec['task'];p=read(review.twin('tasks/'+t+'.json',data['cases'][t]))
        require(rec==mini(p,t),'parent')
        current[t]=dict(author=steps[t]['chosen'],label=rec,actions=[p['winner'],p['loser']],columns=columns({k:v[8*i:8*i+8]for k,v in feed.items()}))
    require(len(current)==128 and len(source)==720,'actual size')
    paths={key:coverage.extra.ordinary(path)[0]['replacements']for key,path in SUB.items()}
    for key in changes:
        require(set(paths[key])=={t for t,q in changes[key].items()if q['kind']=='changed'}and
                all(q['kind']in ('changed','unchanged')for q in changes[key].values()),'all replacements')
    results={}
    for s in 'AB':
        ctx=setting(s);owner={}
        with side.torch.inference_mode():
            for key,delta in paths.items():
                cases={}
                for t,v in sorted(delta.items()):
                    item=changes[key][t]
                    require(item['alternative_record']['path']==sha(pack(v['record'])) and v['record']['success'],'verified alternate')
                    a=rebuild(ctx,t,v,source[t],steps)
                    require(a['shape']==item['alternative'] and a['original']==item['alternative_approved'],'narrowing')
                    cases[t]=a
                owner[key]=cases
        results[s]=save(BASE/(s+'-checks.json'),owner)
    require(results['A']==results['B'],'pair evidence')
    owner['joint']={**owner['endpoint'],**owner['suffix']}
    cases={key:contrast(current,vv,ctx['pilot'])for key,vv in owner.items()}
    issued=issue(current,cases,read(ROOT/'registration.json')['spec'])
    fact=issued['actual']['per_task']
    for k,(q,_)in cases.items():
        counts=Counter()
        for t,r in q['cases'].items():
            old=fact.get(t,0)
            counts.update(affected=1,actual_issues=old,changed=int(not r['same_tensor']),affected_issues=0 if r['same_tensor']else old,
                lost=int(r['actual']is not None and r['proposed']is None),gained=int(r['actual']is None and r['proposed']is not None))
        detail={a:b for a,b in issued.get(k,{}).items()if a!='per_task'}
        print(k,dict(counts),q['admission'],detail,flush=True)
        q['totals']=counts
    require(read(reg)==plan(),'unchanged')
    final=dict(plan=digest(reg),results=results,choices={k:q[0]for k,q in cases.items()},draws=issued,
        limit='No re-training. Fixed other offers and both S37 actors. Changed inputs measure exposure and cannot prove a nonzero gradient or a change to the original M1.')
    print(name(BASE),save(BASE/'verified.json',final))
if __name__=='__main__':
    if sys.argv[1:] == ['plan']:print(name(BASE),save(BASE/'plan.json',plan()))
    elif sys.argv[1:]==['run']:run()
    else:raise ValueError('plan or run')
