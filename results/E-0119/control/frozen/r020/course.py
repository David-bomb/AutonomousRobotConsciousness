"""Strict course execution. No transfer of an unverified generation."""
import time
import random
from pathlib import Path
import scope113 as s
import snap
from schedule114 import Lessons, schedule
from orient116 import ENDS, ARCH

def ackfile(arm,n):
    return s.WORK/'gates'/arm/f'{n:04d}.json'

def approve(arm,tip,parent,prior,checker,wait=False,source_lock=None):
    s.check(source_lock in (None,s.LOCK),'source lock')
    path=ackfile(arm,tip['index'])
    if wait:
        start=time.monotonic()
        while not path.exists() and time.monotonic()-start<3600:
            time.sleep(2)
    s.check(path.is_file(),'no review for '+str(tip['index']))
    raw=path.read_bytes()
    import json
    record=json.loads(raw)
    expected=dict(lane=s.WORK.name,arm=arm,code=(source_lock or s.LOCK),verdict='pass',parent=parent,
                  prior_gate=prior,reviewer_sha=checker,**tip)
    s.check(all(k in record and record[k]==v for k,v in expected.items()),'gate mismatch')
    return s.sha(raw)

def provenance(root,arm,reg,n,external,checker,source_lock=None):
    prior=None
    initial=dict(registration=reg,index=0,meta=reg,counts={})
    anchor=initial
    for i in range(1,n+1):
        p=ackfile(arm,i)
        rec=s.read(p)
        candidate=dict(index=i,meta=rec['meta'],counts=rec['counts'],registration=reg)
        prior=approve(arm,candidate,anchor['meta'],prior,checker,source_lock=source_lock)
        anchor=candidate
    s.check((prior or '-')==external,'external root')
    seq=snap.verified(root,anchor)
    for j,item in enumerate(seq,1):
        rec=s.read(ackfile(arm,j))
        s.check(item[2]==rec['meta'] and item[1]['counts']==rec['counts'],'gate history')
    return anchor,prior

def check_budget(counts,cfg,index):
    waves=sum(b['waves'] for b in cfg[:index])
    s.check(counts['waves']==waves and counts['groups']==32*waves and counts['rides']==256*waves
            and counts['steps']>=counts['rides'],'budget')

def train(arm,learn,begin,end,external,checker,*,pilot=False):
    import torch
    from checks114 import bank
    from learn114 import ViewPolicy, roll, update
    from grpo113 import summary
    s.check(arm in (('continuous','restart') if pilot else ENDS),'arm')
    start,stop=int(begin),int(end)
    plan=schedule(pilot) if pilot else schedule(False)[:ENDS[arm]]
    s.check(0<=start<stop<=len(plan) and len(checker)==64,'bounds/approval')
    arch=ARCH[arm]
    mode='adaptive'
    key='pilot' if pilot else 'course'
    profile=s.cuda()
    maps=bank('learn',learn)
    gen=Lessons(maps,mode,control=arm=='plain22')
    act=ViewPolicy(arch)
    opt=torch.optim.Adam(act.net.parameters(),lr=plan[0]['rate'],foreach=False,fused=False)
    permutation=random.Random(s.key(key,'permute',0))
    counts=dict(waves=0,groups=0,rides=0,steps=0,updates=0)

    def capture():
        out=dict(model=act.net.state_dict(),adam=opt.state_dict(),queue=gen.state(),
                 counts=dict(counts),shuffle=permutation.getstate(),
                 actions=dict(next=counts['groups'],comparison=key,algorithm='touch116+PCG64.Gumbel'))
        out['global']=s.globals_state()
        return out

    registration=dict(arm=arm,code=s.LOCK,learn=learn,seed=s.SEED,plan=plan,mode=mode,architecture=arch,
                      initial=snap.parts(capture()),cuda=profile,checker=checker)
    d=s.WORK/'runs'/arm
    reg=s.sha(s.pack(registration))
    s.space()
    if not d.exists():
        s.check(start==0 and external=='-','missing parent')
        s.put(d/'registration.json',registration)
    anchor,prior=provenance(d,arm,reg,start,external,checker)
    if start:
        check_budget(anchor['counts'],plan,start)
        payload=snap.restore(d,anchor)
        s.check(payload['queue']['draws']==payload['actions']['next']==payload['counts']['groups'],'actions')
        act.net.load_state_dict(payload['model'],strict=True)
        opt.load_state_dict(payload['adam'])
        gen.apply(payload['queue'])
        counts.update(payload['counts'])
        permutation.setstate(payload['shuffle'])
        s.set_globals(payload['global'])
        s.check(snap.parts(capture())==snap.parts(payload),'state after restoration')
    print('START',arm,reg,start,stop,flush=True)
    for i in range(start+1,stop+1):
        s.space()
        snap.verified(d,anchor)
        cfg=plan[i-1]
        for pg in opt.param_groups:
            pg['lr']=cfg['rate']
        started=time.monotonic()
        waves=[]
        for _ in range(cfg['waves']):
            pairs,labels=gen.issue(cfg)
            if cfg['stage']==1:
                from touch116 import wave
                groups,noise,stats=wave(act,opt,pairs,labels,key,arm,permutation)
            else:
                paths,groups,noise=roll(act,pairs,labels,8,key,cfg['temp'])
                stats=update(act,opt,paths,groups,cfg['temp'],permutation)
                del paths
            counts['groups']+=len(groups)
            counts['rides']+=8*len(groups)
            counts['steps']+=stats['transitions']
            counts['updates']+=stats['updates']
            counts['waves']+=1
            gen.observe(groups)
            waves.append(dict(groups=groups,stats=stats,noise=noise))
        check_budget(counts,plan,i)
        s.check(gen.draws==counts['groups'],'draws')
        totals=summary([r for wave in waves for g in wave['groups'] for r in g['rides']])
        report=dict(index=i,stage=cfg['stage'],counts=dict(counts),summary=totals,
                    signals=sum(w['stats']['informative']for w in waves),
                    gradients=sum(w['stats']['nonzero']for w in waves))
        if pilot:
            s.check(report['gradients']>0,'pilot failed to move')
        parent=anchor['meta']
        anchor=snap.save(d,anchor,capture(),waves,report)
        print('AWAIT',arm,i,anchor['meta'],s.pack(report).decode(),round(time.monotonic()-started,2),
              torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),flush=True)
        prior=approve(arm,anchor,parent,prior,checker,wait=True)
        print('ACCEPT',arm,i,prior,flush=True)
        if i<stop and (d/'PAUSE').exists():
            print('PAUSED',arm,i,prior,flush=True)
            return
        if cfg['last'] and i<stop and not pilot:
            raise ValueError('new stage requires separate launch')
    print('SEALED',arm,stop,flush=True)

def run(*args):
    train(*args)
