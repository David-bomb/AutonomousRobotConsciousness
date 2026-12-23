"""J. Independent checks of the label, stored action streams, physics and training receipts."""
from __future__ import annotations
import json
import math
import os
import random
import sys
import zlib
import scope113 as s
import jpolicy113 as j
import jtrain113 as tr
import session113 as st
import corpus113 as data
import numpy as np
import torch


def tape_order(rows):
    draw=random.Random(11308)
    labels=sorted(set(v['family']for v in rows))
    decks={k:[v['name']for v in rows if v['family']==k]for k in labels}
    for v in decks.values():
        draw.shuffle(v)
        v.reverse()
    out=[]
    while len(out)<900:
        for k in draw.sample(labels,10):
            out.append((k,decks[k].pop()))
    s.check(len(out)==len({v[1]for v in out})==900 and not any(decks.values()) and st.key(out)==j.QUEUE,'task order')
    return out


def check_panel(r,p):
    rec=s.read(r/'init/receipt.json')
    panel=st.load_tensor(r/'init/fit.pt',rec['panel'])
    s.check(st.tensors_digest(panel)==rec['fit'],'fit')
    x=panel['x'].double();target=panel['y'];y=(target-target.mean(1,keepdim=True)).double()
    s.check(x.shape==(900,71)and y.shape==(900,8)and torch.isfinite(x).all()and torch.isfinite(y).all(),'fit data')
    # Independent CPU least squares check of the GPU normal equations.
    a=torch.cat((x,math.sqrt(.1)*torch.eye(71,dtype=x.dtype)),0)
    b=torch.cat((y,y.new_zeros(71,8)),0)
    coeff=torch.linalg.lstsq(a,b,driver='gels').solution.float()
    err=float((coeff-panel['full']).abs().max())
    proj=(coeff[:,1]-coeff[:,3])*.5
    applied=panel['applied']
    s.check(err<2e-5 and panel['residual']<1e-7 and torch.allclose(proj,panel['projected'],rtol=1e-5,atol=1e-6)
            and torch.equal(applied,panel['projected'] if p['recipe']['arm']=='transfer' else torch.zeros_like(applied)),
            'teacher projection')
    change=panel['warm']-panel['old']
    s.check(float(change[:,[0,2,4,5,6,7]].abs().max())==0. and
            torch.allclose(change[:,1],(x@applied.double()).float().relu(),atol=2e-5,rtol=2e-5) and
            torch.allclose(change[:,1],-change[:,3],atol=2e-5,rtol=2e-5),'projection axis')
    return dict(x=st.tensors_digest(panel['x']),y=st.tensors_digest(target),base=st.tensors_digest(panel['old']),
                full=st.tensors_digest(panel['full']),projection=st.tensors_digest(panel['projected']),
                residual=panel['residual'],cpu_error=err,fit=rec['fit'],initial=rec['start'])


def check_wave(record,idx,pairs,origins):
    from lessons113 import replay
    keys=record['queue'];n=len(keys)
    s.check(n<=16 and n and idx==record['offset'] and len(record['rides'])==4*n and
            keys==[v[1]for v in origins[idx:idx+n]],'wave partition')
    noise=np.stack([np.random.Generator(np.random.PCG64(np.random.SeedSequence([11309,k,1130901]))).gumbel(size=(4,8))
                    for k in range(idx,idx+n)])
    lp=np.asarray(record['logp'],dtype=np.float64)
    s.check(lp.shape==(n,8)and np.isfinite(lp).all()and abs(np.exp(lp).sum(1)-1).max()<2e-6,'log probabilities')
    picked=np.argmax(lp[:,None,:]+noise,axis=-1)
    s.check(st.tensors_digest(torch.from_numpy(noise))==record['noise'] and picked.tolist()==record['sample'],'sample')
    rewards=[]
    for k,path in enumerate(record['rides']):
        s.check(int(path['commands'][0])==picked[k//4,k%4],'first action')
        rewards.append(replay(pairs[keys[k//4]].task(),path)['actual_return'])
    chunks=np.array(rewards).reshape(n,4)
    advantages=(chunks-chunks.mean(axis=1,keepdims=True))/(1e-4+chunks.std(axis=1,keepdims=True))
    s.check(record['informative']==int((np.ptp(chunks,axis=1)>0).sum())and
            record['mixed']==sum(0<(v>0).sum()<4 for v in chunks) and
            abs(record['loss'][0]+advantages.mean())<1e-5 and record['clipped'][0]==0. and
            record['log_gaps'][0]==0. and 0<=record['log_gaps'][1]<80 and
            all(len(record[k])==2 and all(math.isfinite(a)for a in record[k])
                for k in ('norms','loss','clipped','changes','log_gaps')),'statistics')
    return idx+n


def prove(label,h,c):
    from lessons113 import Map
    r=st.directory(label)
    j.guard(r,tr.CHECK)
    p,chain,v=tr.done(r,h,c)
    res=check_panel(r,p)
    rows=data.bank('learn');origins=tape_order(rows)
    maps={v['name']:Map(v) for v in rows}
    seq=[];offset=0
    for z,b in chain:
        d=st.stage(r,b['block'])
        waves=json.loads(zlib.decompress((d/'waves.z').read_bytes()))
        stats=s.read(d/'summary.json')
        s.check(tr.summary(waves)==stats,'statistics')
        for a in waves:
            s.check(len(a['queue'])==min(16,b['counts']['groups']-offset),'wave width')
            offset=check_wave(a,offset,maps,origins)
        vstate=st.load_tensor(d/'state.pt',b['files']['state.pt'])
        s.check(offset==b['counts']['groups'] and waves[-1]['shift']==st.tensors_digest(vstate['net']['head.shift']),
                'end of block')
        seq.append(dict(approval=z,parts=b['parts'],counts=b['counts'],tape=b['files']['waves.z'],
                        summary=stats,queue=st.key([w['queue']for w in waves]),noise=st.key([w['noise']for w in waves]),
                        actions=st.key([ride['commands']for w in waves for ride in w['rides']])))
    s.check(s.READS=={s.TRAIN} and tr.validate(r,h)==p and s.digest(r/'complete.json')==c,'scope')
    doc=dict(id=label,reg=h,complete=c,mode=p['purpose'],arm=p['recipe']['arm'],panel=res,learn=v['learn'],
             physics=True,blocks=seq,queue=j.QUEUE,code=p['code'],origin=p['initial'],
             limit='Physics, logged first-action draws and CPU fit checked. Network trace requires training repeat.')
    print(label,s.put(r/'trace.json',doc),offset,flush=True)


def receipt(label,h,c,q):
    r=st.directory(label)
    p,chain,v=tr.done(r,h,c)
    file=r/'trace.json'
    s.check(s.digest(file)==q,'proof')
    x=s.read(file)
    s.check(x['id']==label and x['reg']==h and x['complete']==c and x['mode']==p['purpose']
            and x['arm']==p['recipe']['arm'] and x['queue']==j.QUEUE and x['physics'] and
            x['code']==p['code'] and x['origin']==p['initial'] and x['learn']==v['learn']
            and x['panel']['fit']==s.read(r/'init/receipt.json')['fit'],'wrong proof')
    for u,(z,b) in zip(x['blocks'],chain,strict=True):
        s.check(u['approval']==z and u['parts']==b['parts'] and u['counts']==b['counts']
                and u['tape']==b['files']['waves.z'] and u['summary']==s.read(st.stage(r,b['block'])/'summary.json'),
                'unconfirmed proof')
    return x


def matched(a,b):
    s.check(all(a[k]==b[k]for k in ('arm','panel','learn','queue','code','origin'))and
            all({k:v for k,v in l.items()if k!='approval'}=={k:v for k,v in r.items()if k!='approval'}
                for l,r in zip(a['blocks'],b['blocks'],strict=True)),'different training')


def require_boundaries(a,b):
    s.check([a['id'],b['id']]==['probe-j-one','probe-j-two'] and
            [a['mode'],b['mode']]==['one','two'] and a['arm']==b['arm']=='transfer','probe roles')
    for name,expected in ((a['id'],[(1,2)]),(b['id'],[(1,1),(2,2)])):
        root=st.directory(name)
        stats=s.read(root/'complete.json')
        s.check(stats['attempts']==len(expected) and all(stats['counts'][k]==v for k,v in
                dict(groups=20,waves=2,rides=80,updates=4).items()),'pilot volume')
        anchor=s.digest(root/'registration.json')
        for idx,(left,right) in enumerate(expected,1):
            d=root/'attempts'/f'{idx:04d}'
            lo=s.read(d/'begin.json');hi=s.read(d/'end.json')
            s.check((lo['first'],lo['until'],hi['last'])==(left,right,right) and
                    lo['anchor']==anchor and hi['terminal']==(right==2),'restart not demonstrated')
            anchor=s.digest(d/'end.json')
        s.check(anchor==stats['summary'],'end')
    matched(a,b)


def pilot_evidence(key,control):
    path=s.HERE/'confirm/probe-j-one--probe-j-two.json'
    s.check(s.digest(path)==key,'probe receipt')
    z=s.read(path)
    a,b=[receipt(*z[k])for k in ('left','right')]
    require_boundaries(a,b)
    s.check(z['blocks']==a['blocks'] and a['panel']==z['panel'] and a['learn']==z['learn'] and
            all(s.read(st.directory(t['id'])/'registration.json')['checks']==control for t in [a,b]),
            'unverified control')
    return a,b


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    s.install('train'if mode=='prove'else 'report')
    if mode=='prove':
        prove(*args)
    else:
        s.check(mode in ('pilot','repeat') and len(args)==8,'command')
        a=receipt(*args[:4]);b=receipt(*args[4:])
        roles=['one','two']if mode=='pilot'else ['candidate','repeat']
        s.check([a['mode'],b['mode']]==roles and not s.READS,'role')
        if mode=='pilot':require_boundaries(a,b)
        else:
            s.check(b['id']=='check-'+a['id'],'repeat label')
            matched(a,b)
        d=s.HERE/'confirm'/(args[0]+'--'+args[4]+'.json')
        print('matched',s.put(d,dict(left=args[:4],right=args[4:],blocks=a['blocks'],learn=a['learn'],panel=a['panel'])))
