"""E-0113 J. Separate lineage and a fixed endpoint, with one immutable state per block."""
from __future__ import annotations
import json
import math
import os
import random
import sys
import zlib

import scope113 as s
import jpolicy113 as j
import corpus113 as data
import session113 as st
import torch
import numpy as np

FILES=(*st.CONTROL,'jpolicy113','jtrain113','jproof113','jscore113','jcheck113')
CUTS=(64,256,512,768,900)
CHECK=s.HERE/'checks/j-first-01/passed.json'
COUNTS=('groups','waves','updates','rides','commands')
KEYS=('net','adam','counts','globals','schedule','actions','shuffle')
MODES=('candidate','repeat','one','two')


def specification(arm,mode,control,probe):
    s.check(arm in j.ARMS and mode in MODES and (mode in MODES[:2] or arm=='transfer'),'mode')
    import jcheck113 as qc
    profile=qc.verified(control)
    s.check(s.digest(data.SPLIT)==st.SPLIT_SHA and profile['strict'],'split/profile')
    j.archive()
    pilot=mode in MODES[2:]
    if not pilot:
        path=s.HERE/'confirm/probe-j-one--probe-j-two.json'
        s.check(s.digest(path)==probe,'missing pilot')
        v=s.read(path)
        s.check([v[k][0]for k in ('left','right')]==['probe-j-one','probe-j-two']and
                v['blocks'][-1]['counts']['updates']==4 and v['blocks'][-1]['counts']['groups']==20,'pilot')
    else:
        s.check(probe=='none','pilot key')
    name=('probe-j-'+mode if pilot else ('check-' if mode=='repeat' else '')+'j-'+arm)
    recipe=dict(arm=arm,lr=j.LR,queue=j.QUEUE,order_seed=11308,random_stream='PCG64(11309, ordinal, 1130901)',
                temperature=j.TEMP,group=4,wave=16,ratio=[.8,1.2],clip_norm=1.,epochs=2,
                cuts=[16,20] if pilot else list(CUTS),decision='first only, greedy suffix',
                ridge=j.RIDGE,projection='positive east-west half difference on 900 starts'if arm=='transfer'else 'zero',
                fitting='ridge both lines, no teacher weights in final policy',weights='mean over groups and first actions',
                mutable='128 pre-ReLU shifts only when no previous move, fresh Adam')
    return dict(id=name,seed=j.SEED,purpose=mode,recipe=recipe,code=s.sources(*FILES),control=s.sources(*st.CONTROL),
                initial=dict(archive=j.MANIFEST,seal=j.SEAL,files=j.FILES,tensors=j.DIGEST),inputs=s.BASE_CODE,
                dev=s.DEV_SHA,train=s.TRAIN_SHA,split=st.SPLIT_SHA,profile=profile,checks=control,probe=probe,
                assessment=dict(first='transfer',selection='last budget',monitor=False,action='greedy first maximum',
                                release=mode=='candidate',panel='dev E-0018',batch=j.WIDTH,duplicate='forbidden'))


def register(arm,mode,check,probe,digest):
    p=specification(arm,mode,check,probe)
    if mode in MODES[:2]:
        from jproof113 import pilot_evidence
        pilot_evidence(probe,check)
    r=st.directory(p['id'])
    s.check(not s.READS and not os.path.lexists(r),'prior run')
    h=st.key(p)
    if digest!='preview':
        s.check(digest==h,'signature')
        r.mkdir(parents=True,exist_ok=False)
        s.check(s.put(r/'registration.json',p)==h,'write')
    print(r.name,h,flush=True)


def validate(r,h):
    f=r/'registration.json'
    s.check(s.digest(f)==h,'registration')
    v=s.read(f)
    s.check(v['id']==r.name and v==specification(v['recipe']['arm'],v['purpose'],v['checks'],v['probe']),'plan')
    return v


def capture(net,opt,counts):
    return dict(net=net.state_dict(),adam=opt.state_dict(),counts=dict(counts),
                globals=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate()),
                schedule=dict(queue=j.QUEUE,next=counts['groups']),shuffle='no shuffle between two epochs',
                actions=dict(seed=j.SEED,tag=1130901,ordinal=counts['groups']))


def parts(v):
    s.check(set(v)==set(KEYS),'state keys')
    return {k:st.tensors_digest(v[k]) for k in KEYS}


def verify_payload(v,n,coef):
    s.check(set(v)==set(KEYS) and set(v['counts'])==set(COUNTS)
            and all(type(m)is int and m>=0 for m in v['counts'].values()) and v['counts']['groups']==n and
            v['counts']['rides']==4*n and v['counts']['waves']==(n+15)//16 and
            v['counts']['updates']==2*((n+15)//16)and v['counts']['commands']>=4*n,'counters')
    s.check(v['schedule']==dict(queue=j.QUEUE,next=n) and v['actions']==dict(seed=j.SEED,tag=1130901,ordinal=n)
            and v['shuffle']=='no shuffle between two epochs','cursors')
    weights=v['net']
    s.check(torch.equal(weights['head.beta'].cpu(),coef.cpu()) and weights['head.shift'].shape==(128,) and
            all(t.dtype==torch.float32 and torch.isfinite(t).all().item()for t in weights.values()) and
            st.tensors_digest({k:t for k,t in weights.items()if k not in ('head.shift','head.beta')})
            ==j.DIGEST['RN49'],'parent')
    adam=v['adam']
    s.check(len(adam['param_groups'])==1 and adam['param_groups'][0]['params']==[0] and set(adam['state'])=={0},'Adam')
    group=adam['param_groups'][0]
    s.check(group['lr']==j.LR and group['weight_decay']==0 and group['betas']==(.9,.999)and group['eps']==1e-8
            and not any(group.get(k,False)for k in ('foreach','fused','capturable','maximize','differentiable',
                                                     'amsgrad','decoupled_weight_decay')),'hyperparameters')
    rng=v['globals']
    s.check(set(rng)=={'torch','cuda','python'} and
            all(rng[k].dtype==torch.uint8 and rng[k].ndim==1 and len(rng[k])>0 for k in ('torch','cuda'))
            and type(rng['python'])is tuple and len(rng['python'])==3,'RNG format')
    rec=adam['state'][0]
    s.check(set(rec)=={'step','exp_avg','exp_avg_sq'} and rec['step'].ndim==0 and
            rec['step'].dtype==torch.float32 and rec['step'].item()==v['counts']['updates'] and
            all(rec[k].shape==(128,) and rec[k].dtype==torch.float32 and torch.isfinite(rec[k]).all().item()
                for k in ('exp_avg','exp_avg_sq')) and (rec['exp_avg_sq']>=0).all().item(),'moments')


def restore(v,signed,n,coef,net,opt):
    import copy
    # The attempt's externally signed end must already have authenticated this exact receipt.
    s.check(parts(v)==signed,'wrong generation')
    verify_payload(v,n,coef)
    s.check(v['adam']['param_groups']==opt.state_dict()['param_groups'] and
            len(opt.param_groups)==1 and len(opt.param_groups[0]['params'])==1 and
            opt.param_groups[0]['params'][0] is net.head.shift,'optimizer parameters')
    gs=v['globals']
    s.check(set(gs)=={'torch','cuda','python'} and
            all(gs[k].dtype==torch.uint8 and gs[k].ndim==1 for k in ('torch','cuda')),'RNG')
    torch.Generator().set_state(gs['torch'])
    torch.Generator(device='cuda').set_state(gs['cuda'])
    random.Random(0).setstate(gs['python'])
    net.load_state_dict(v['net'],strict=True)
    opt.load_state_dict(copy.deepcopy(v['adam']))
    torch.set_rng_state(gs['torch'])
    torch.cuda.set_rng_state(gs['cuda'])
    random.setstate(gs['python'])
    counts=dict(v['counts'])
    s.check(parts(capture(net,opt,counts))==signed,'incomplete restore')
    return counts


def exact(folder,names):
    s.check(folder.is_dir() and {s.native(e).name for e in folder.iterdir()}==set(names),'unaccounted files')


def initial(r,p,h,net,opt,counts,panel,first):
    data=dict(fit=st.tensors_digest(panel),start=parts(capture(net,opt,counts)))
    path=r/'init'
    if first:
        path.mkdir(exist_ok=False)
        fit=s.put(path/'fit.pt',st.tensors_bytes(panel))
        sig=s.put(path/'receipt.json',dict(reg=h,panel=fit,**data))
        s.ticket(path/'COMMIT',dict(receipt=sig))
    sig=s.digest(path/'receipt.json')
    rec=s.read(path/'receipt.json')
    s.check(s.read(path/'COMMIT')==dict(receipt=sig) and rec==dict(reg=h,panel=rec['panel'],**data),'initialization')
    prior=st.load_tensor(path/'fit.pt',rec['panel'])
    s.check(st.tensors_digest(prior)==data['fit'],'ridge reconstruction')
    return sig,rec


def summary(waves):
    seq=[r for w in waves for r in w['rides']]
    ns=[z for w in waves for z in w['norms']]
    return dict(groups=len(seq)//4,waves=len(waves),rides=len(seq),commands=sum(v['steps']for v in seq),
                success=sum(v['success']for v in seq),updates=len(ns),nonzero=sum(v>0 for v in ns),
                shifted=sum(v>0 for w in waves for v in w['changes']),reward=math.fsum(v['actual_return'] for v in seq),
                informative=sum(w['informative']for w in waves),mixed=sum(w['mixed']for w in waves),
                suffix=sum(w['unique']for w in waves),max_norm=max(ns),loss=math.fsum(t for w in waves for t in w['loss'])/len(ns))


def save(r,i,h,prior,init,packet,waves):
    d=st.stage(r,i)
    d.mkdir(exist_ok=False,parents=True)
    values={'state.pt':st.tensors_bytes(packet),'weights.pt':st.tensors_bytes(packet['net']),
            'waves.z':zlib.compress(s.pack(waves),level=4),'summary.json':s.pack(summary(waves))}
    files={k:s.put(d/k,x) for k,x in values.items()}
    doc=dict(id=r.name,reg=h,block=i,prior=prior,initial=init,files=files,counts=packet['counts'],parts=parts(packet))
    receipt=s.put(d/'receipt.json',doc)
    s.put(d/'COMMIT',receipt.encode('ascii'))
    return receipt,doc


def inspect(r,h,p,n,load=False):
    begin=r/'init'
    exact(begin,('receipt.json','fit.pt','COMMIT'))
    if n:exact(r/'blocks',[f'{i:04d}'for i in range(1,n+1)])
    else:s.check(not os.path.lexists(r/'blocks'),'unexpected blocks')
    prior=s.digest(begin/'receipt.json')
    doc=s.read(begin/'receipt.json')
    s.check(s.read(begin/'COMMIT')==dict(receipt=prior) and doc['reg']==h,'initial seal')
    panel=st.load_tensor(begin/'fit.pt',doc['panel'])
    s.check(st.tensors_digest(panel)==doc['fit'],'initial terms')
    start=doc['start']
    out=[]
    counts=dict.fromkeys(COUNTS,0)
    for i,end in enumerate(p['recipe']['cuts'][:n],1):
        d=st.stage(r,i)
        exact(d,('COMMIT','receipt.json',*st.OUTPUTS))
        z=s.digest(d/'receipt.json')
        v=s.read(d/'receipt.json')
        s.check((d/'COMMIT').read_text('ascii')==z and v['id']==r.name and v['block']==i and
                v['prior']==prior and v['initial']==start and v['reg']==h and set(v['files'])==set(st.OUTPUTS)
                and all(s.digest(d/k)==g for k,g in v['files'].items()),'chain')
        s.check(v['parts']['globals']==doc['start']['globals'],'unexpected global RNG consumption')
        stats=s.read(d/'summary.json')
        counts={k:w+stats[k]for k,w in counts.items()}
        s.check(v['counts']==counts and counts['groups']==end and counts['waves']==(end+15)//16
                and counts['updates']==2*counts['waves'] and counts['rides']==4*end,'counts')
        if load:
            state=st.load_tensor(d/'state.pt',v['files']['state.pt'])
            verify_payload(state,end,panel['applied'])
            s.check(parts(state)==v['parts']and state['counts']==counts and
                    st.tensors_digest(st.load_tensor(d/'weights.pt',v['files']['weights.pt']))==v['parts']['net'],'state')
            s.check(summary(json.loads(zlib.decompress((d/'waves.z').read_bytes())))==stats,'summary')
        start=v['parts'];prior=z
        out.append((z,v))
    s.check(len(out)==n,'limit')
    return out


def anchors(r,h,p,n,chain):
    # Each new process must know the SHA of the preceding durable end, not just a local pointer.
    s.check(type(n)is int and 0<=n<=len(p['recipe']['cuts']),'attempt count')
    if n:exact(r/'attempts',[f'{i:04d}'for i in range(1,n+1)])
    else:s.check(not os.path.lexists(r/'attempts'),'pending attempt')
    ref=h;cursor=1
    for idx in range(1,n+1):
        root=r/'attempts'/f'{idx:04d}'
        expected={'begin.json','end.json'}
        if (root/'PAUSE').is_file():
            expected.add('PAUSE')
            s.check((root/'PAUSE').read_bytes()==b'','PAUSE must be empty')
        exact(root,expected)
        a=s.read(root/'begin.json');z=s.read(root/'end.json')
        s.check(cursor<=len(chain) and a['reg']==h and a['attempt']==idx and a['first']==cursor and a['anchor']==ref and
                a['initial']==chain[cursor-1][1]['initial'],'attempt')
        last=z['last']
        s.check(z['begin']==s.digest(root/'begin.json')and cursor<=last<=a['until']<=len(p['recipe']['cuts']) and
                z['receipt']==chain[last-1][0]and z['parts']==chain[last-1][1]['parts']
                and z['terminal']==(last==len(p['recipe']['cuts'])),'end')
        ref=s.digest(root/'end.json')
        cursor=last+1
    s.check(cursor==len(chain)+1,'cut mismatch')
    return ref


def train(label,h,first,until,attempt,anchor):
    r=st.directory(label)
    p=validate(r,h)
    if p['purpose'] in MODES[:2]:
        from jproof113 import pilot_evidence
        pilot_evidence(p['probe'],p['checks'])
    j.guard(r,CHECK)
    s.check(p==validate(r,h),'guard mismatch')
    cuts=p['recipe']['cuts']
    first,until,attempt=map(int,(first,until,attempt))
    s.check(1<=first<=until<=len(cuts) and 1<=attempt<=first and not os.path.lexists(r/'complete.json')
            and not os.path.lexists(st.stage(r,first)) and not os.path.lexists(r/'attempts'/f'{attempt:04d}'),'boundary')
    if first==1:
        s.check(attempt==1 and anchor==h,'initial pin')
        exact(r,('registration.json',))
    else:
        exact(r,('registration.json','attempts','blocks','init'))
        before=inspect(r,h,p,first-1,True)
        s.check(anchors(r,h,p,attempt-1,before)==anchor,'prior seal')
    s.check(s.setup(j.SEED)==p['profile'],'profile')
    api=j.legacy();items=j.lessons()
    net,old,starts,panel=j.init(api,items,p['recipe']['arm'])
    opt=j.adam(net)
    counts=dict.fromkeys(COUNTS,0)
    prior,_=initial(r,p,h,net,opt,counts,panel,first==1)
    chain=inspect(r,h,p,first-1,True)
    s.check(anchors(r,h,p,attempt-1,chain)==anchor,'external end')
    if chain:
        prior,last=chain[-1]
        v=st.load_tensor(st.stage(r,first-1)/'state.pt',last['files']['state.pt'])
        counts=restore(v,last['parts'],cuts[first-2],panel['applied'],net,opt)
    root=r/'attempts'/f'{attempt:04d}'
    root.mkdir(exist_ok=False,parents=True)
    begin=s.ticket(root/'begin.json',dict(reg=h,first=first,until=until,attempt=attempt,anchor=anchor,
                   initial=parts(capture(net,opt,counts)),utc=s.utc()))
    for i in range(first,until+1):
        if i>first and (root/'PAUSE').exists():
            i-=1
            break
        init=parts(capture(net,opt,counts))
        waves=[]
        while counts['groups']<cuts[i-1]:
            a=counts['groups'];b=min(a+16,cuts[i-1])
            sub=items[a:b]
            x,lp,acts,rides,size,noise=j.simulate(api,net,old,sub,j.SEED,a)
            upd=j.update(net,opt,x,lp,acts,rides)
            waves.append(dict(offset=a,queue=[t.source for m,t in sub],unique=size,noise=noise,rides=rides,
                              shift=st.tensors_digest(net.head.shift),**upd))
            counts['waves']+=1;counts['groups']=b;counts['updates']+=2
            counts['rides']+=len(rides);counts['commands']+=sum(t['steps']for t in rides)
        state=capture(net,opt,counts)
        j.invariant(net,panel['applied'])
        verify_payload(state,cuts[i-1],panel['applied'])
        prior,current=save(r,i,h,prior,init,state,waves)
        print(s.utc(),label,i,counts,summary(waves)['informative'],prior,flush=True)
        if (root/'PAUSE').exists():
            break
    s.check(s.READS=={s.TRAIN} and p==validate(r,h),'scope')
    chain=inspect(r,h,p,i,True)
    done=i==len(cuts)
    end=s.put(root/'end.json',dict(begin=begin,last=i,terminal=done,receipt=prior,parts=current['parts'],utc=s.utc()))
    s.check(anchors(r,h,p,attempt,chain)==end,'end chain')
    print('end',end,flush=True)
    if done:
        scores=torch.as_tensor(np.stack(j.predict(api,net,starts)),device='cuda')
        def change(z):
            return int((scores.argmax(1)!=z.argmax(1)).sum().item())
        shift=net.head.shift.detach()
        movement=dict(shift_cells=int(torch.count_nonzero(shift)),shift_max=float(shift.abs().max()),
                      versus_ridge=change(panel['warm']),versus_parent=change(panel['old']),
                      ridge_effect=int((panel['warm'].argmax(1)!=panel['old'].argmax(1)).sum().item()),
                      scored=st.tensors_digest(scores))
        s.check(parts(capture(net,opt,counts))==current['parts'],'changed during measurement')
        print('complete',s.put(r/'complete.json',dict(reg=h,attempts=attempt,summary=end,parts=current['parts'],
               last=prior,counts=counts,learn=movement)),flush=True)


def done(r,h,c):
    p=validate(r,h)
    outputs={'registration.json','attempts','blocks','init','complete.json'}
    if (r/'trace.json').is_file():outputs.add('trace.json')
    exact(r,outputs)
    chain=inspect(r,h,p,len(p['recipe']['cuts']),True)
    last=chain[-1][1]
    f=r/'complete.json'
    s.check(s.digest(f)==c,'completion')
    v=s.read(f)
    s.check(v['reg']==h and v['summary']==anchors(r,h,p,v['attempts'],chain) and v['last']==chain[-1][0]
            and v['parts']==last['parts'] and v['counts']==last['counts'],'generation')
    return p,chain,v


if __name__=='__main__':
    task,*args=sys.argv[1:]
    s.install('train' if task=='train' else 'report')
    {'train':train,'register':register}[task](*args)
