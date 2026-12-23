"""J. Reserve both terminal checkpoints before any dev visit, then check fixed tapes."""
from __future__ import annotations
import hashlib
import json
import math
import os
import sys
import scope113 as s
import jpolicy113 as j
import jtrain113 as tr
import jproof113 as qc
import session113 as store
import score113 as sc
from score113 import authorize,external,free,locations,verify_record

BOX=s.HERE/'assignments/j-final-01'
PILOT=s.HERE/'confirm/probe-j-one--probe-j-two.json'


def candidate(name,pins):
    r=store.directory(name)
    reg,c,h=pins
    trace=qc.receipt(name,*pins)
    p,chain,d=tr.done(r,reg,c)
    s.check(p['purpose']=='candidate' and p['assessment']['release'] and d['counts']['updates']==114
            and d['counts']['groups']==900 and p['recipe']['cuts']==list(tr.CUTS),'candidate budget')
    actor=sc.candidate(chain,5)
    s.check(actor['net']!=trace['panel']['initial']['net'] and d['learn']['shift_cells']>0 and
            sum(b['summary']['nonzero']for b in trace['blocks'])>0 and actor['net']==d['parts']['net'],'flat training')
    return r,p,actor,trace


def slate(pilot,*args):
    s.check(s.digest(PILOT)==pilot and len(args)==6,'qualification')
    probe=s.read(PILOT)
    a,b=qc.pilot_evidence(pilot,s.digest(tr.CHECK))
    s.check(a['mode']=='one' and b['mode']=='two' and a['blocks']==probe['blocks'],'probe')
    ids=['j-'+arm for arm in j.ARMS]
    ready={}
    for k,name in enumerate(ids):
        pins=list(args[3*k:3*k+3])
        r,p,actor,x=candidate(name,pins)
        s.check(p['probe']==pilot and p['code']==a['code'] and x['arm']==j.ARMS[k] and
                x['panel']['projection']==a['panel']['projection'],'probe vs training')
        ready[name]=dict(reg=pins[0],complete=pins[1],trace=pins[2],selected=actor)
    l,r=[qc.receipt(name,*args[3*k:3*k+3]) for k,name in enumerate(ids)]
    s.check(all(l[k]==r[k]for k in ('code','queue','origin')) and
            all(l['panel'][k]==r['panel'][k]for k in ('x','y','base','projection','full'))
            and l['panel']['initial']['net']!=r['panel']['initial']['net']
            and ready[ids[0]]['selected']['net']!=ready[ids[1]]['selected']['net'],'pair')
    for left,right in zip(l['blocks'],r['blocks'],strict=True):
        s.check(all(left[k]==right[k]for k in ('queue','noise')) and
                all(left['counts'][k]==right['counts'][k]for k in ('groups','waves','updates','rides')),'budget')
    return dict(pilot=pilot,args=list(args),ready=ready,primary='j-transfer',parent='RN49',
                comparison='j-plain',budget=900,dev=s.DEV_SHA)


def nominate(pilot,*args):
    proposal=slate(pilot,*args)
    s.check(not os.path.lexists(BOX) and not s.READS,'already set')
    for name,m in proposal['ready'].items():
        r=store.directory(name)
        free(r,'dev',m['selected'],sc.scores(r)/'dev')
        s.check(not os.path.lexists(sc.scores(r)),'prior assessment')
    key=s.ticket(BOX/'slate.json',proposal)
    rows={}
    for name,m in proposal['ready'].items():
        rows[name]=s.ticket(sc.scores(store.directory(name))/'nomination.json',dict(slate=key,**m))
    print('sealed',s.ticket(BOX/'sealed.json',dict(slate=key,signatures=rows)),key,rows,flush=True)


def accepted(name,seal,nom):
    x=s.read(BOX/'sealed.json')
    s.check(s.digest(BOX/'sealed.json')==seal and s.digest(BOX/'slate.json')==x['slate']
            and x['signatures'][name]==nom,'slate seal')
    plan=s.read(BOX/'slate.json')
    s.check(plan==slate(plan['pilot'],*plan['args']),'changed registrations')
    for k,v in plan['ready'].items():
        p=sc.scores(store.directory(k))/'nomination.json'
        s.check(s.digest(p)==x['signatures'][k] and s.read(p)==dict(slate=x['slate'],**v),'nomination')
    v=plan['ready'][name]
    r=store.directory(name)
    return r,v['reg'],tr.validate(r,v['reg']),v['selected']


def weights(run,plan,ref):
    import torch
    state=store.load_tensor(store.stage(run,ref['block'])/'weights.pt',ref['weights'])
    s.check(store.tensors_digest(state)==ref['net'],'net')
    actor=j.add_head(j.parent(j.legacy(),'RN49'),state['head.beta'].cuda())
    actor.load_state_dict(state,strict=True)
    actor.eval().requires_grad_(False)
    j.invariant(actor)
    s.check(store.tensors_digest(actor.state_dict())==ref['net']and
            all(x.is_cuda and not x.requires_grad for x in actor.parameters()),'actor state')
    return actor


def rides(api,net,pairs,fixed=None):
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
        for v,l in zip(new,j.predict(api,net,new),strict=True):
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
    result=rides(j.legacy(),net,pairs)
    s.check(s.READS=={expected} and store.tensors_digest(net.state_dict())==ref['net']
            and s.sources(*store.CONTROL)==plan['control'] and plan['code']==s.sources(*tr.FILES),'post-flight')
    target=root/'outcomes.json'
    h=s.put(target,dict(ticket=token,**result))
    doc=verify_record(target,reg,ref,which,panel_hash)
    s.ticket(ext/'completed.json',dict(assignment=key,issued=token,ticket_key=guard,result=h))
    external(run,reg,plan,ref,which,proof,root)
    print(s.utc(),which,ref['block'],h,doc['totals']['success'],doc['totals']['steps'],
          'unique',doc['unique_views'],'min_margin',doc['minimum_gap'],flush=True)
    return dict(**ref,result=h,totals=doc['totals'])


def dev(name,seal,nom):
    r,h,p,ref=accepted(name,seal,nom)
    root=sc.scores(r)/'dev'
    free(r,'dev',ref,root)
    s.check(s.setup(j.SEED)==p['profile'],'profile')
    issue(r,h,p,ref,'dev',sc.panel('dev'),root,nom)


def replay(name,seal,nom,result):
    r,h,p,ref=accepted(name,seal,nom)
    root=sc.scores(r)/'dev'
    f=root/'outcomes.json'
    doc=verify_record(f,h,ref,'dev',s.DEV_SHA)
    evidence=external(r,h,p,ref,'dev',nom,root)
    s.check(s.digest(f)==result and not os.path.lexists(root/'verified.json')
            and s.setup(j.SEED)==p['profile'],'replay')
    model=weights(r,p,ref)
    checked=rides(j.legacy(),model,sc.panel('dev'),fixed=doc['traces'])
    s.check(s.pack(doc)==s.pack(dict(ticket=doc['ticket'],**checked)) and s.digest(f)==result and
            store.tensors_digest(model.state_dict())==ref['net'] and s.READS=={s.DEV},'different replay')
    print('verified',s.put(root/'verified.json',dict(result=result,reg=h,ref=ref,proof=nom,
          commands=checked['totals']['steps'],success=checked['totals']['success'],
          logits=checked['logits'],control=p['control'],external=evidence,utc=s.utc())))


if __name__=='__main__':
    which,*params=sys.argv[1:]
    s.install('report'if which=='nominate'else which)
    {'dev':dev,'replay':replay,'nominate':nominate}[which](*params)
