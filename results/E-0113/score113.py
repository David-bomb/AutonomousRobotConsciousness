"""One deterministic policy per evaluation. A second pass can only verify fixed actions."""
from __future__ import annotations
import hashlib
import math
import os
import sys

import scope113 as s
import corpus113 as data
import session113 as store

FORWARD=32
TIEBREAK=['success desc','return desc','bumps asc','commands asc','block asc']


def scores(run):
    return s.native(s.HERE/'scores'/store.naming(run.name))


def locations(run,which,ref):
    base=s.HERE/'assignments'
    s.check(which in ('dev','monitor'),'unknown role')
    name=run.name if which=='dev' else run.name+'-'+str(ref['block'])
    target=s.native(base/which/name)
    key=store.key([s.DEV_SHA,ref['net']])
    global_lock=s.native(base/'dev-policy'/(key+'.json')) if which=='dev' else None
    return target,global_lock


def authorize(run,reg,plan,ref,which,proof):
    return dict(id=run.name,reg=reg,training=s.digest(run/'complete.json'),proof=proof,
                actor=ref,control=plan['control'],protocol=plan['assessment'],role=which,
                panel=s.DEV_SHA if which=='dev' else s.TRAIN_SHA,split=plan['split'])


def free(run,which,ref,root):
    paths=[root,*locations(run,which,ref)]
    s.check(all(not os.path.lexists(s.native(p))for p in paths if p is not None),'previous assignment')


def external(run,reg,plan,ref,which,proof,folder):
    """Check independent reservation, actor lock and the receipt outside the score folder."""
    ext,lock=locations(run,which,ref)
    issue=folder/'issued.json'
    result=folder/'outcomes.json'
    claim=ext/'assignment.json'
    binding=authorize(run,reg,plan,ref,which,proof)
    row=s.read(issue)
    key=s.digest(claim)
    s.check(s.read(claim)==binding and row['assignment']==key and row['proof']==proof and
            row['ticket_key']==(s.digest(lock) if lock else None) and
            (lock is None or s.read(lock)==dict(assignment=key,**binding)) and
            s.read(ext/'completed.json')==dict(assignment=key,issued=s.digest(issue),
            ticket_key=row['ticket_key'],result=s.digest(result)),'external assignment')
    return s.digest(ext/'completed.json')


def procedure(cfg):
    return dict(blocks=[i for i,b in enumerate(cfg['blocks'],1) if b['monitor']],
                cohort='monitor from pinned E-0093 split, families 10 x 10',
                selection=TIEBREAK, dev='one E-0018 panel after binding one nomination',
                decision='largest raw logit, lowest Move index on equality',
                inference=FORWARD, forward='public features only, no action mask',
                repeat='identical tensor hashes share their outcome within the course',
                physical='fresh Environment exact native level, 8*area, health period 2')


def rank(row):
    v=row['totals']
    return (-v['success'],-v['ret'],v['bumps'],v['steps'],row['block'])


def validate(run,reg):
    plan=store.verify_config(run,reg)
    cfg=plan['recipe']
    s.check(plan['control']==s.sources(*store.CONTROL) and plan['assessment']==procedure(cfg)
            and plan['purpose']=='candidate','unregistered assessment')
    done=s.read(run/'complete.json')
    closure=run/'attempts'/f"{done['attempt']:04d}"/'end.json'
    s.check(done==dict(summary=s.digest(closure),**s.read(closure)) and done['terminal']
            and done['reg']==reg and done['finished']==len(cfg['blocks']),'incomplete candidate')
    chain=store.inspect_chain(run,reg,check_tapes=True)
    s.check(len(chain)==done['finished'] and chain[-1][0]==done['last'] and
            chain[-1][1]['counts']==done['counts'],'wrong closure')
    return plan,chain


def candidate(chain,i):
    h,item=chain[i-1]
    s.check(item['block']==i,'wrong snapshot')
    return dict(block=i,receipt=h,weights=item['files']['weights.pt'],net=item['parts']['net'])


def weights(run,plan,ref):
    import torch
    from navigator113 import Navigator
    cfg=plan['recipe']
    file=store.stage(run,ref['block'])/'weights.pt'
    state=store.load_tensor(file,ref['weights'])
    s.check(store.tensors_digest(state)==ref['net'],'candidate identity')
    actor=Navigator(cfg['channels'],cfg['hidden'])
    actor.load_state_dict(state,strict=True)
    actor=actor.eval().requires_grad_(False).cuda()
    s.check(not actor.training and all(not x.requires_grad and x.is_cuda for x in actor.parameters())
            and store.tensors_digest(actor.state_dict())==ref['net'],'unfrozen actor')
    return actor


def panel(which):
    from lessons113 import Map
    if which=='monitor':
        s.check(s.ROLE=='monitor','monitor scope')
        rows=data.bank('monitor')
    else:
        s.check(which=='dev' and s.ROLE in ('dev','replay'),'dev scope')
        rows=list(data.population(s.DEV).values())
    s.check(len(rows)==100==len({x['name']for x in rows}),'wrong panel')
    return [(m.family,m.task())for m in map(Map,rows)]


def forward(net,views):
    import numpy as np
    import torch
    from navigator113 import encode,batch
    scores=[]
    with torch.inference_mode():
        for j in range(0,len(views),FORWARD):
            block=[encode(v) for v in views[j:j+FORWARD]]
            inputs=batch(block+[block[0]]*(FORWARD-len(block)))
            z=net(*inputs)[:len(block)].cpu().numpy()
            s.check(z.shape==(len(block),8) and np.isfinite(z).all(),'wrong scores')
            scores.extend(z)
    return scores


def rides(net,pairs,fixed=None):
    """With fixed records, never feed an inferred action to the simulator."""
    import numpy as np
    from lessons113 import Ride
    from grpo113 import summary
    active=list(range(len(pairs)))
    envs=[Ride(None,t,exact=True) for _,t in pairs]
    known={}
    cache=hashlib.sha256()
    margin=math.inf
    ties=near=0
    if fixed is not None:
        s.check(len(fixed)==len(pairs) and [r['name'] for r in fixed]==
                [t.source for _,t in pairs], 'wrong fixed panel')
    while active:
        views=[envs[i].view() for i in active]
        new=list(dict.fromkeys(v for v in views if v not in known))
        for v,l in zip(new,forward(net,new),strict=True):
            top=np.sort(l)
            known[v]=(int(np.argmax(l)),float(top[-1])-float(top[-2]))
            cache.update(l.astype('<f4',copy=False).tobytes())
        remaining=[]
        for i,v in zip(active,views,strict=True):
            greedy,gap=known[v]
            margin=min(margin,gap)
            ties+=gap==0.
            near+=gap<1e-5
            r=envs[i]
            if fixed is not None:
                a=int(fixed[i]['commands'][len(r.commands)])
                s.check(a==greedy,'disagrees with frozen action')
            else:
                a=greedy
            if not r.step(a):
                remaining.append(i)
        active=remaining
    traces=[dict(name=t.source,family=family,shortest=t.length,direct=t.direct,**r.record())
            for r,(family,t) in zip(envs,pairs,strict=True)]
    if fixed is not None:
        s.check(s.pack(fixed)==s.pack(traces),'wrong trace')
    return dict(traces=traces,totals=summary(traces),unique_views=len(known),logits=cache.hexdigest(),
                minimum_gap=margin,near_ties=near,ties=ties)


def verify_record(file,reg,ref,which,panel_hash):
    from grpo113 import summary
    doc=s.read(file)
    begin=s.read(file.parent/'issued.json')
    s.check(doc['ticket']==s.digest(file.parent/'issued.json') and begin['reg']==reg
            and begin['ref']==ref and begin['which']==which and begin['panel']==panel_hash
            and len(doc['traces'])==100==len({r['name']for r in doc['traces']})
            and doc['totals']==summary(doc['traces']),'measurement integrity')
    return doc


def issue(run,reg,plan,ref,which,pairs,root,proof):
    expected=s.TRAIN if which=='monitor' else s.DEV
    s.check(s.READS=={expected},'panel scope')
    net=weights(run,plan,ref)
    panel_hash=s.INPUTS[expected]
    free(run,which,ref,root)
    ext,lock=locations(run,which,ref)
    binding=authorize(run,reg,plan,ref,which,proof)
    ext.mkdir(exist_ok=False,parents=True)
    key=s.ticket(ext/'assignment.json',binding)
    guard=s.ticket(lock,dict(assignment=key,**binding)) if lock else None
    root.mkdir(exist_ok=False,parents=True)
    token=s.ticket(root/'issued.json',dict(reg=reg,ref=ref,which=which,panel=panel_hash,
                                           proof=proof,utc=s.utc(),assignment=key,ticket_key=guard))
    result=rides(net,pairs)
    s.check(s.READS=={expected} and store.tensors_digest(net.state_dict())==ref['net']
            and s.sources(*store.CONTROL)==plan['control'],'post-flight')
    target=root/'outcomes.json'
    h=s.put(target,dict(ticket=token,**result))
    doc=verify_record(target,reg,ref,which,panel_hash)
    s.ticket(ext/'completed.json',dict(assignment=key,issued=token,ticket_key=guard,result=h))
    external(run,reg,plan,ref,which,proof,root)
    print(s.utc(),which,ref['block'],h,doc['totals']['success'],doc['totals']['steps'],
          'unique',doc['unique_views'],'min_margin',doc['minimum_gap'],flush=True)
    return dict(**ref,result=h,totals=doc['totals'])


def nomination(run,reg,plan,chain):
    root=scores(run)/'monitor'
    intent=s.read(root/'request.json')
    s.check(intent['reg']==reg and intent['training']==s.digest(run/'complete.json') and
            intent['assessment']==plan['assessment'],'wrong monitor request')
    roster=s.read(data.SPLIT)['panels']['monitor']
    refs={}
    rows=[]
    for i in plan['assessment']['blocks']:
        c=candidate(chain,i)
        key=c['net']
        if key not in refs:
            refs[key]=c
        path=root/key/'outcomes.json'
        doc=verify_record(path,reg,refs[key],'monitor',s.TRAIN_SHA)
        external(run,reg,plan,refs[key],'monitor',s.digest(root/'request.json'),path.parent)
        s.check([r['name']for r in doc['traces']]==roster and
                s.read(path.parent/'issued.json')['proof']==s.digest(root/'request.json'),
                'changed monitor panel')
        rows.append(dict(**c,reused_from=refs[key]['block'],result=s.digest(path),totals=doc['totals']))
    chosen=min(rows,key=rank)
    return dict(reg=reg,monitor=s.digest(root/'request.json'),rank=TIEBREAK,rows=rows,
                selected=candidate(chain,chosen['block']))


def monitor(run,reg,complete):
    plan,chain=validate(run,reg)
    out=scores(run)
    s.check(complete==s.digest(run/'complete.json') and not os.path.lexists(out),'training or prior claim')
    for i in plan['assessment']['blocks']:
        c=candidate(chain,i)
        free(run,'monitor',c,out/'monitor'/c['net'])
    profile=s.setup(plan['seed'])
    s.check(profile==plan['profile'],'execution profile')
    pairs=panel('monitor')
    key=s.ticket(out/'monitor/request.json',dict(reg=reg,training=complete,
                 assessment=plan['assessment'],utc=s.utc()))
    used=set()
    for i in plan['assessment']['blocks']:
        ref=candidate(chain,i)
        net=ref['net']
        if net in used:
            continue
        issue(run,reg,plan,ref,'monitor',pairs,out/'monitor'/net,key)
        used.add(net)
    s.check(complete==s.digest(run/'complete.json') and validate(run,reg)==(plan,chain),'changed run')
    nom=nomination(run,reg,plan,chain)
    print('nomination',s.put(out/'nomination.json',nom),nom['selected'],flush=True)


def assigned(run,reg,proof):
    plan,chain=validate(run,reg)
    file=scores(run)/'nomination.json'
    s.check(s.digest(file)==proof and s.read(file)==nomination(run,reg,plan,chain),'wrong nomination')
    return plan,s.read(file)['selected']


def dev(run,reg,proof):
    plan,ref=assigned(run,reg,proof)
    free(run,'dev',ref,scores(run)/'dev')
    s.check(s.setup(plan['seed'])==plan['profile'],'different profile')
    pairs=panel('dev')
    issue(run,reg,plan,ref,'dev',pairs,scores(run)/'dev',proof)


def verify_dev(run,reg,result):
    path=scores(run)/'dev/outcomes.json'
    proof=s.digest(scores(run)/'nomination.json')
    plan,ref=assigned(run,reg,proof)
    doc=verify_record(path,reg,ref,'dev',s.DEV_SHA)
    evidence=external(run,reg,plan,ref,'dev',proof,path.parent)
    s.check(s.digest(path)==result and s.read(path.parent/'issued.json')['proof']==proof
            and not (path.parent/'verified.json').exists(),'different or verified measurement')
    s.check(s.setup(plan['seed'])==plan['profile'],'profile')
    pairs=panel('dev')
    net=weights(run,plan,ref)
    checked=rides(net,pairs,fixed=doc['traces'])
    s.check(s.pack(doc)==s.pack(dict(ticket=doc['ticket'],**checked)) and s.digest(path)==result and
            store.tensors_digest(net.state_dict())==ref['net'] and s.READS=={s.DEV},'different replay')
    print('verified',s.put(path.parent/'verified.json',dict(result=result,reg=reg,ref=ref,proof=proof,
          commands=checked['totals']['steps'],success=checked['totals']['success'],
          logits=checked['logits'],control=plan['control'],external=evidence,utc=s.utc())),flush=True)


if __name__=='__main__':
    method,label,reg,approval=sys.argv[1:]
    s.install(method)
    {'monitor':monitor,'dev':dev,'replay':verify_dev}[method](store.directory(label),reg,approval)
