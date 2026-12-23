"""J post-training analysis. Historical commands are immutable and never replaced."""
from __future__ import annotations
from collections import Counter
import json
import math
import os
import sys
import scope113 as s
import jpolicy113 as j
import jscore113 as js
import session113 as st
import score113 as sc
from report113 import summary,compare,grouped

RN='5cfd8ba12428019181437c346763c50e5ee0d2e785fd3785c62a69cefc08b7fa'
MANIFEST='b201bd4c333cc9b523a7b05aa91d13352e1fb9538560b46c5a59def7a725fee1'
SEAL='0cfb93d07bb8f4a8de26e7762325fa710441bc19f82a847a82003186ca9e3778'
OUT=s.HERE/'reports'
ANALYSIS=('report_j113','design/diagnose','report113')


def measured(seal,keys):
    v=s.read(js.BOX/'sealed.json')
    s.check(s.digest(js.BOX/'sealed.json')==seal and len(keys)==2,'scope')
    rows={}
    for k,name in enumerate(('j-plain','j-transfer')):
        nom=v['signatures'][name]
        r,h,p,ref=js.accepted(name,seal,nom)
        root=sc.scores(r)/'dev'
        s.check(s.digest(root/'verified.json')==keys[k],'proof')
        proof=s.read(root/'verified.json')
        rec=sc.verify_record(root/'outcomes.json',h,ref,'dev',s.DEV_SHA)
        s.check(proof['proof']==nom and proof['reg']==h and proof['ref']==ref and
                proof['result']==s.digest(root/'outcomes.json') and proof['logits']==rec['logits'] and
                proof['external']==sc.external(r,h,p,ref,'dev',nom,root) and p['control']==proof['control'] and
                rec['totals']['steps']==proof['commands']and rec['totals']['success']==proof['success'],'new data')
        rows[name]=rec['traces']
    return rows


def reference(seal,keys):
    # Gate both independent J receipts before opening the historical comparison.
    new=measured(seal,keys)
    s.check(s.ROLE in ('report','replay') and not s.READS,'role')
    j._reference_open=True
    try:
        root=j.REFERENCE
        s.check(s.digest(root/'seal.json')==SEAL and s.read(root/'seal.json')['manifest']==MANIFEST
                and s.digest(root/'manifest.json')==MANIFEST and s.read(root/'manifest.json')['sha']==RN
                and s.digest(root/'rn49-dev.json')==RN,'RN49 receipt')
        old=s.read(root/'rn49-dev.json')
    finally:
        j._reference_open=False
    s.check(sum(a['success']for a in old)==49 and sum(a['steps']for a in old)==5312 and
            len(set(a['name'] for a in old))==len(old)==100,'historical anchor')
    return new,old


def fixed(seal,a,b):
    from lessons113 import Ride
    f=OUT/'j-reference.json'
    s.check(not os.path.lexists(f),'earlier compatibility')
    _,old=reference(seal,[a,b])
    p=s.read(st.directory('j-plain')/'registration.json')
    s.check(s.setup(j.SEED)==p['profile'],'profile')
    api=j.legacy()
    actor=j.parent(api,'RN49')
    records={z['name']:z for z in old}
    panel=sc.panel('dev')
    s.check(set(records)==set(t.source for _,t in panel),'panel')
    trips=[Ride(None,t,exact=True)for _,t in panel]
    known={};active=list(range(len(panel)))
    incompatible=0;count=0;steps=0;changed=set()
    while active:
        views=[trips[k].view() for k in active]
        new=list(dict.fromkeys(v for v in views if v not in known))
        known.update((v,int(x.argmax()))for v,x in zip(new,j.predict(api,actor,new),strict=True))
        nxt=[]
        for k,view in zip(active,views,strict=True):
            q=trips[k]
            item=records[q.task.source]
            idx=len(q.commands)
            command=int(item['commands'][idx])
            steps+=1
            if command!=known[view]:
                incompatible+=1;changed.add(k)
            if not q.step(command):
                nxt.append(k)
                continue
            m=q.record()
            s.check(all(item[z]==m[z] for z in ('status','steps','commands','success','bumps','refuels','repairs'))
                    and math.isclose(m['actual_return'],item['actual_return'],rel_tol=0.,abs_tol=1e-8),'physics')
            count+=1
        active=nxt
    s.check(count==100 and steps==5312 and s.READS=={s.DEV}and st.tensors_digest(actor.state_dict())==j.DIGEST['RN49'],'suffix')
    print('verified',s.put(f,dict(rn=RN,dev=s.DEV_SHA,seal=seal,keys=[a,b],code=s.sources(*ANALYSIS),
                mismatches=incompatible,trips=len(changed),steps=steps,rows=count,profile=p['profile'])),incompatible,flush=True)


def verify_diagnosis(d,proof,reg,rows,archive,dist):
    s.check(d['source']==s.sources(*st.CONTROL) and d['code']==s.digest(s.HERE/'design/diagnose.py')and
            d['proof']==proof and d['reg']==reg and d['panel']==s.DEV_SHA and d['m1']==s.M1_SHA
            and d['labels']==s.LABEL_SHA and len(d['maps'])==100,'diagnosis binding')
    cur={r['name']:r for r in rows}
    prev={r['name']:r for r in archive}
    s.check(set(cur)==set(prev)==set(dist)=={r['name']for r in d['maps']},'identities')
    for r in d['maps']:
        k=r['name']
        y=r['current'];a=cur[k]
        s.check(y['name']==r['archived']['name']==k and y['family']==a['family'] and y['skill']==dist[k][2]
                and y['win']==a['success'] and r['archived']['win']==prev[k]['success'] and
                r['pair']==str(int(prev[k]['success']))+str(int(a['success'])) and
                y['station_count']==a['repairs']+a['refuels'] and y['inconsistent_actions']==0
                and all(y[v]==a[v]for v in ('status','steps','bumps')),'row verification')
    main=d['aggregate']
    s.check(main['n']==100 and main['success']==sum(a['success']for a in rows)
            and main['status']==dict(Counter(a['status']for a in rows)) and main['bumps']==sum(a['bumps']for a in rows)
            and main['command_count']==sum(a['steps']for a in rows),'diagnosed totals')
    for k,group in d['by_class'].items():
        selection=[v for v in rows if dist[v['name']][2]==k]
        s.check(group['n']==len(selection) and group['success']==sum(q['success']for q in selection)
                and group['command_count']==sum(q['steps']for q in selection),'diagnosed class')


def emit(seal,a,b,legacy,da,db):
    arms=['j-plain','j-transfer']
    keys=[a,b]
    new,old=reference(seal,keys)
    path=OUT/'j-reference.json'
    ref=s.read(path)
    s.check(s.digest(path)==legacy and ref['seal']==seal and ref['keys']==keys and ref['rn']==RN and
            ref['rows']==100 and ref['steps']==5312 and ref['dev']==s.DEV_SHA and ref['code']==s.sources(*ANALYSIS)
            and ref['profile']==s.read(st.directory('j-plain')/'registration.json')['profile']
            and 0<=ref['trips']<=min(ref['mismatches'],100) and ref['mismatches']<=ref['steps'],'comparison proof')
    labels=json.loads(s.data(s.LABELS))
    m1=json.loads(s.data(s.M1))
    dist=labels['distances']
    s.check(not labels['disagreements']and labels['dev']==s.DEV_SHA and
            Counter(v[2]for v in dist.values())==dict(optional=15,on_path=77,detour=8) and
            len(m1)==100 and sum(v['steps']for v in m1)==9975 and sum(v['success']for v in m1)==50,'reference labels')
    members={}
    for name,d in zip(arms,(da,db),strict=True):
        s.check(s.digest(OUT/('diagnose-'+name+'.json'))==d,'diagnosis')
        root=st.directory(name)
        seq=s.read(root/'trace.json')
        link=s.read(sc.scores(root)/'nomination.json')
        s.check(s.digest(root/'trace.json')==link['trace'],'trace')
        rows=new[name]
        verify_diagnosis(s.read(OUT/('diagnose-'+name+'.json')),keys[arms.index(name)],link['reg'],rows,m1,dist)
        def pair(prev):
            z=compare(rows,prev)
            z['classes']={k:dict(Counter(dist[t][2]for t in z[k]))for k in ('gained','lost')}
            return z
        z=dict(name=name,training=seq['blocks'],init=seq['panel'],learn=seq['learn'],
               reference=link,dev=summary(rows),by_class=grouped(rows,lambda r:dist[r['name']][2]),
               family=grouped(rows,lambda r:r['family']),vs_RN49=pair(old),vs_M1=pair(m1))
        if name=='j-transfer':
            z['vs_plain']=pair(new['j-plain'])
        members[name]=z
    pins=dict(seal=seal,verified=keys,comparison=legacy,diagnoses=[da,db],rn=RN,m1=s.M1_SHA,labels=s.LABEL_SHA)
    out=dict(pins=pins,code=s.sources(*ANALYSIS),members=members,primary='j-transfer',
             compatible=not ref['mismatches'],seeds=[j.SEED],scope='historical continuation only',
             comparison='paired fixed actions' if not ref['mismatches'] else 'descriptive only: incompatible RN49 computations',
             scores=[members[k]['dev']['wins']for k in arms])
    s.check(s.READS=={s.LABELS,s.M1},'report scope')
    print('reported',s.put(OUT/'series-j.json',out),out['scores'],flush=True)


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    s.install('replay' if mode=='fixed' else 'report')
    {'fixed':fixed,'emit':emit}[mode](*args)
