"""Online curriculum for E-0113. No checkpoints from older policies, no external action labels."""
from __future__ import annotations
import collections
import copy
import os
import random
import sys
import time

import scope113 as s
import corpus113 as data
import session113 as storage

STAGES = (
    # Name, blocks of eight waves, learning rate, temperature, ordinary radii,
    # slots for service / native / retry of the 32, maximum approach / exit depth.
    ('touch',   6,.0016,.70,(1,),             0, 0,0,0,0),
    ('turn',    8,.0012,.80,(1,2,2,3,3,4),    0, 0,0,0,0),
    ('near',    8,.0008,.85,(2,3,4,5,6,8),    8, 0,0,1,3),
    ('exit',    8,.0005,.95,(3,5,7,9,12),    16, 0,2,3,5),
    ('long',    8,.00035,.90,(6,8,12,16,24), 12, 6,2,4,8),
    ('native',  8,.00020,.85,(8,16,24,32),    6,18,4,5,12),
    ('retain',  8,.00010,.80,(12,16,24,32),   4,20,4,6,16),
)


def protocol(mode):
    s.check(mode in ('course','probe'),'unknown recipe')
    phases=[]
    for tag,amount,rate,temp,radii,service,native,retry,lead,leave in STAGES:
        count=amount if mode=='course' else 1
        for i in range(count):
            phases.append(dict(name=tag,waves=8 if mode=='course' else 2,lr=rate,temp=temp,
                radii=list(radii),service=service,native=native,retry=retry,lead=lead,leave=leave,
                monitor=i+1==count))
    return dict(mode=mode,groups=32,width=8,epochs=2,batch_size=256,eps=1e-4,clip=[.8,1.2],
                channels=6,hidden=96,blocks=phases,flat='skip complete group',
                length='trajectory mean before shuffle, normal minibatch mean including tail',
                reward='terminal log-linear-exp cap .15; zero at non-finish',
                failure='one FIFO retry of weak groups, pending capacity 128, no per-map dev feedback')


class Course:
    """Independent RNG for the decks and the layout of local exercises."""
    def __init__(self,seed):
        from lessons113 import Map
        rows=data.bank('learn')
        self.maps={r['name']:Map(r)for r in rows}
        self.keys=list(self.maps)
        self.general=random.Random(seed+1)
        self.extra=random.Random(seed+2)
        self.pool={k:[] for k in ('native','near','service')}
        self.retry=collections.deque(maxlen=128)
        self.service_index=0

    def capture(self):
        return dict(general=self.general.getstate(),extra=self.extra.getstate(),
                    pools=copy.deepcopy(self.pool),retry=list(self.retry),service=self.service_index)

    def apply(self,d):
        for k,v in d['pools'].items():
            s.check(k in self.pool and set(v)<=self.maps.keys() and len(set(v))==len(v),'deck')
        s.check(set(d['pools'])==set(self.pool) and len(d['retry'])<=128,'missing deck')
        for row in d['retry']:
            self.maps[row['source']].restore(row)
        self.general.setstate(d['general'])
        self.extra.setstate(d['extra'])
        self.pool=copy.deepcopy(d['pools'])
        self.retry=collections.deque(d['retry'],maxlen=128)
        self.service_index=d['service']

    def take(self,kind):
        if not self.pool[kind]:
            decks=[]
            for i in range(10):
                deck=self.keys[i::10]
                self.general.shuffle(deck)
                decks.append(deck)
            line=[]
            for j in range(90):
                order=list(range(10))
                self.general.shuffle(order)
                line.extend(decks[i][j]for i in order)
            self.pool[kind]=line[::-1]
        return self.maps[self.pool[kind].pop()]

    def lessons(self,block,size):
        schedule=['native']*block['native']+['service']*block['service']+['retry']*block['retry']
        s.check(len(schedule)<=size,'wave configuration')
        schedule+=['near']*(size-len(schedule))
        self.general.shuffle(schedule)
        pairs=[]
        metadata=[]
        for kind in schedule:
            label=dict(request=kind)
            m=t=None
            if kind=='retry' and self.retry:
                row=self.retry.popleft()
                m=self.maps[row['source']]
                t=m.restore(row)
            elif kind=='native':
                m=self.take('native')
                t=m.task()
            elif kind=='service':
                idx=self.service_index
                self.service_index+=1
                symbol='FR'[idx%2]
                sector=(idx//2)%8
                limit=block['lead']
                lead=self.extra.randint(1,limit)
                leave=self.extra.randint(2,block['leave'])
                label.update(symbol=symbol,sector=sector,approach=lead,departure=leave)
                for trial in range(12):
                    m=self.take('service')
                    t=m.service(self.extra,symbol,lead,leave,sector)
                    if t:
                        break
                label['attempts']=trial+1
            if t is None:
                m=self.take('near')
                r=self.extra.choice(block['radii'])
                slack=0 if block['name']=='touch' else self.extra.randint(0,min(6,1+r//3))
                t=m.short(self.extra,r,slack)
                label.update(radius=r,slack=slack)
            s.check(m.name==t.source and t.source in self.maps,'origin')
            pairs.append((m,t))
            metadata.append(label)
        return pairs,metadata

    def feedback(self,groups):
        for g in groups:
            if g['issued']['request']=='retry':
                continue
            good=sum(r['success'] and r['steps']<=g['task']['length']+1 for r in g['rides'])
            if 2*good < len(g['rides']):
                self.retry.append(g['task'])


def state_of(net,optim,course,counts,shuffle,actions):
    import torch
    return dict(net=net.state_dict(),adam=optim.state_dict(),schedule=course.capture(),counts=counts.copy(),
                globals=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                             python=random.getstate()),shuffle=shuffle.getstate(),
                actions=copy.deepcopy(actions.bit_generator.state))


def init(cfg,seed):
    import torch
    import numpy as np
    from navigator113 import Navigator
    profile=s.setup(seed)
    net=Navigator(cfg['channels'],cfg['hidden']).cuda()
    optim=torch.optim.Adam(net.parameters(),lr=cfg['blocks'][0]['lr'])
    course=Course(seed)
    counts=dict(waves=0,steps=0,groups=0,rides=0,updates=0)
    return profile,(net,optim,course,counts,random.Random(seed+3),np.random.default_rng(seed+4))


def restore(run,checkpoints,objects):
    """The recipient is new and private. Nothing can sample until this returns."""
    import torch
    item=checkpoints[-1][1]
    root=storage.stage(run,item['block'])
    payload=storage.load_tensor(root/'state.pt',item['files']['state.pt'])
    s.check(storage.state_parts(payload)==item['parts'] and item['counts']==payload['counts'],'mixed state')
    net,optim,course,counts,shuffle,actions=objects
    raw=payload['adam']
    params=list(net.parameters())
    ids=list(range(len(params)))
    s.check(all(x is y for x,y in zip(params,optim.param_groups[0]['params'],strict=True))
            and all(bool(torch.isfinite(t).all()) for t in payload['net'].values()),'weight binding')
    s.check(len(raw['param_groups'])==1 and raw['param_groups'][0]['params']==ids and
            set(raw['state'])==(set(ids) if item['counts']['updates'] else set()),'optimizer')
    for k,t in raw['state'].items():
        s.check(t['step'].item()==item['counts']['updates'] and t['step'].ndim==0 and
                all(t[f].shape==params[k].shape and t[f].dtype==params[k].dtype
                    and bool(torch.isfinite(t[f]).all())for f in ('exp_avg','exp_avg_sq'))
                and not bool((t['exp_avg_sq']<0).any()),'moment')
    course.apply(payload['schedule'])
    counts.update(payload['counts'])
    net.load_state_dict(payload['net'],strict=True)
    optim.load_state_dict(copy.deepcopy(raw))
    s.check(all(x is y for x,y in zip(params,optim.param_groups[0]['params'],strict=True)) and
            all(x in optim.state and optim.state[x]['exp_avg'].is_cuda and
                optim.state[x]['exp_avg_sq'].is_cuda for x in params if item['counts']['updates']),
            'live Adam parameters')
    shuffle.setstate(payload['shuffle'])
    actions.bit_generator.state=payload['actions']
    torch.set_rng_state(payload['globals']['torch'])
    torch.cuda.set_rng_state(payload['globals']['cuda'])
    random.setstate(payload['globals']['python'])
    s.check(storage.state_parts(state_of(*objects))==item['parts'],'different live state')


def block(run,reg,prior,objects,cfg,i):
    import grpo113 as g
    import torch
    net,optim,course,counts,shuffle,actions=objects
    bc=cfg['blocks'][i-1]
    start=time.monotonic()
    initial=storage.state_parts(state_of(*objects))
    optim.param_groups[0]['lr']=bc['lr']
    waves=[]
    for j in range(bc['waves']):
        pairs,meta=course.lessons(bc,cfg['groups'])
        paths,groups=g.collect(net.eval(),pairs,cfg['width'],actions,bc['temp'])
        for row,tag in zip(groups,meta,strict=True):
            row['issued']=tag
        update=g.update(net.train(),optim,paths,groups,bc['temp'],cfg['batch_size'],cfg['epochs'],shuffle)
        course.feedback(groups)
        counts['waves']+=1
        counts['steps']+=update['transitions']
        counts['groups']+=len(groups)
        counts['rides']+=len(paths)
        counts['updates']+=update['updates']
        # The digest binds the behavior probabilities recorded during sampling.
        # A new process can verify them by repeating the whole course.
        import numpy as np
        probs=np.fromiter((p for path in paths for _,_,p in path),dtype='<f4')
        waves.append(dict(wave=counts['waves'],old_logp=s.sha(probs.tobytes()),groups=groups,update=update))
        del paths
    endstate=state_of(*objects)
    s.check(all(bool(torch.isfinite(p).all()) for p in net.parameters()) and s.READS=={s.TRAIN}, 'final state')
    receipt,stats=storage.save_generation(run,i,reg,prior,endstate,waves,initial)
    print(s.utc(),i,bc['name'],stats['success'],stats['n'],'informative',stats['informative'],
          'commands',stats['steps'],'updates',stats['updates'],'sec',round(time.monotonic()-start,1),
          'net',storage.tensors_digest(endstate['net'])[:14],flush=True)
    return receipt


def binding(run,reg,chain,initial,attempt,anchor):
    """Verify every attempt back to a launch with the registered initial state."""
    controls=run/'attempts'
    past=sorted(controls.iterdir()) if controls.is_dir() else []
    s.check(len(past)+1==attempt and not (run/'complete.json').exists(),'wrong attempt')
    pos=0
    prior=None
    previous=reg
    zeros=dict(waves=0,steps=0,groups=0,rides=0,updates=0)
    if chain:
        s.check(chain[0][1]['initial']==initial,'different initial weights')
    for j,p in enumerate(past,1):
        s.check(p.name==f'{j:04d}' and (p/'end.json').is_file(),'open training attempt')
        ticket=s.digest(p/'begin.json')
        begin=s.read(p/'begin.json')
        end=s.read(p/'end.json')
        prepared=s.read(p/'ready.json')
        installed=chain[pos-1][1]['parts'] if pos else initial
        s.check(begin['reg']==reg and begin['start']==pos+1 and begin['prior']==prior
                and begin['anchor']==previous and begin['attempt']==j
                and prepared['ticket']==ticket and prepared['anchor']==prior
                and prepared['initial']==initial and prepared['installed']==installed
                and prepared['profile']==s.read(run/'registration.json')['profile'],'changed entry')
        bound=end['finished']
        s.check(end['reg']==reg and end['attempt']==j and end['ticket']==ticket
                and end['ready']==s.digest(p/'ready.json') and pos<=bound<=min(len(chain),begin['until'])
                and not end['terminal'],'wrong attempt bounds')
        pos=bound
        prior=chain[pos-1][0] if pos else None
        s.check(end['last']==prior and end['counts']==(chain[pos-1][1]['counts']if pos else zeros),
                'attempt detached from training')
        previous=s.digest(p/'end.json')
    s.check(previous==anchor and pos==len(chain),'external resume receipt')
    return prior


def run_line(label,reg,begin,until,attempt,anchor):
    run=storage.directory(label)
    storage.fence(run)
    plan=storage.verify_config(run,reg)
    cfg=plan['recipe']
    s.check(cfg==protocol(cfg['mode']) and plan['code']==s.sources(*storage.CORE)
            and plan['trainer']=='grpo113' and plan['initial']=='random','different training recipe')
    s.check(1<=begin<=until<=len(cfg['blocks']),'range')
    profile,objects=init(cfg,plan['seed'])
    s.check(profile==plan['profile'],'CUDA environment')
    checkpoints=storage.inspect_chain(run,reg,check_tapes=True)
    s.check(len(checkpoints)==begin-1,'different prefix')
    initial=storage.state_parts(state_of(*objects))
    prior=binding(run,reg,checkpoints,initial,attempt,anchor)
    if checkpoints:
        restore(run,checkpoints,objects)
    current=run/'attempts'/f'{attempt:04d}'
    current.mkdir(exist_ok=False,parents=True)
    ticket=s.ticket(current/'begin.json',dict(reg=reg,start=begin,until=until,prior=prior,utc=s.utc(),
                                             attempt=attempt,anchor=anchor))
    ready=s.put(current/'ready.json',dict(initial=initial,profile=profile,anchor=prior,ticket=ticket,
                                         installed=storage.state_parts(state_of(*objects))))
    print(s.utc(),'start',label,begin,until,'attempt',attempt,initial['net'][:16],flush=True)
    previous=prior or reg
    finished=begin-1
    for number in range(begin,until+1):
        if os.path.lexists(current/'PAUSE'):
            break
        previous=block(run,reg,previous,objects,cfg,number)
        finished=number
    s.check(plan['code']==s.sources(*storage.CORE) and s.digest(data.SPLIT)==storage.SPLIT_SHA,'changed input')
    chain=storage.inspect_chain(run,reg,check_tapes=True)
    s.check(len(chain)==finished and (not chain or previous==chain[-1][0]),'chain changed')
    terminal=finished==len(cfg['blocks'])
    entry=dict(reg=reg,ticket=ticket,ready=ready,terminal=terminal,last=previous if finished else None,
               finished=finished,counts=objects[3],utc=s.utc(),attempt=attempt)
    h=s.put(current/'end.json',entry)
    if terminal:
        s.put(run/'complete.json',dict(summary=h,**entry))
    print(s.utc(),'closed',label,h,entry,flush=True)


if __name__=='__main__':
    s.install('train')
    label,h,begin,end,attempt,anchor=sys.argv[1:]
    run_line(label,h,int(begin),int(end),int(attempt),anchor)
