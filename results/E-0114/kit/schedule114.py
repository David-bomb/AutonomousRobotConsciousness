"""Online lessons. Recreate the E-0113 A course from allowed specifications."""
from collections import deque
import copy
import random
import scope113 as s

STAGES = [
    ('touch', 6,.0016,.70,[1],            0, 0,0,0,0),
    ('turn',  8,.0012,.80,[1,2,2,3,3,4],  0, 0,0,0,0),
    ('near',  8,.0008,.85,[2,3,4,5,6,8],  8, 0,0,1,3),
    ('exit',  8,.0005,.95,[3,5,7,9,12],  16, 0,2,3,5),
    ('long',  8,.00035,.90,[6,8,12,16,24],12, 6,2,4,8),
    ('native',8,.00020,.85,[8,16,24,32],  6,18,4,5,12),
    ('retain',8,.00010,.80,[12,16,24,32], 4,20,4,6,16),
]

def schedule(pilot):
    out=[]
    for j,(name,n,lr,t,rs,u,v,w,b,c) in enumerate(STAGES):
        for i in range(n):
            out.append(dict(stage=j+1,name=name,rate=lr,temp=t,radii=rs,service=u,
                            native=v,retry=w,lead=b,leave=c,waves=1 if pilot else 8,last=i==n-1))
    return out[:2] if pilot else out

class Lessons:
    def __init__(self,maps,mode='adaptive'):
        self.maps={m.name:m for m in maps}
        self.mode=mode
        self.order=random.Random(s.key('course','decks'))
        self.sampler=random.Random(s.key('course','tasks'))
        self.pools={kind:[] for kind in ('short','service','original')}
        self.retry=deque(maxlen=128)
        self.history=deque(maxlen=128)
        self.stage=0
        self.request=0
        self.draws=0

    def state(self):
        return dict(order=self.order.getstate(),sampler=self.sampler.getstate(),pools=copy.deepcopy(self.pools),
                    retry=list(self.retry),history=list(self.history),stage=self.stage,mode=self.mode,
                    request=self.request,draws=self.draws)

    def apply(self,d):
        s.check(d['mode']==self.mode and len(d['retry'])<=128 and len(d['history'])<=128,'queue')
        s.check(set(d['pools'])==set(self.pools),'pool')
        for names in d['pools'].values():
            s.check(set(names)<=self.maps.keys() and len(set(names))==len(names),'unknown name')
        for record in d['retry']+d['history']:
            self.maps[record['source']].restore(record)
        self.retry=deque(d['retry'],maxlen=128)
        self.history=deque(d['history'],maxlen=128)
        self.pools=copy.deepcopy(d['pools'])
        self.order.setstate(d['order'])
        self.sampler.setstate(d['sampler'])
        self.request=d['request']
        self.stage=d['stage']
        self.draws=d['draws']

    def draw(self,kind):
        p=self.pools[kind]
        if not p:
            names=list(self.maps)
            strata=[names[i::10] for i in range(10)]
            s.check(all(len(bucket)==90 for bucket in strata),'strata')
            for bucket in strata:
                self.order.shuffle(bucket)
            for i in range(90):
                order=list(range(10))
                self.order.shuffle(order)
                p.extend(strata[j][i] for j in order)
            p.reverse()
        return self.maps[p.pop()]

    def issue(self,cfg):
        if self.stage!=cfg['stage']:
            self.history.clear()
            self.stage=cfg['stage']
        kinds=['original']*cfg['native']+['service']*cfg['service']+['retry']*cfg['retry']
        kinds+=['short']*(32-len(kinds))
        self.order.shuffle(kinds)
        pairs=[]
        labels=[]
        for kind in kinds:
            issue=dict(request=kind,ordinal=self.draws)
            self.draws+=1
            task=None
            if kind=='original':
                m=self.draw(kind)
                task=m.task()
            elif kind=='service':
                c='FR'[self.request%2]
                angle=(self.request//2)%8
                self.request+=1
                lead=self.sampler.randint(1,cfg['lead'])
                leave=self.sampler.randint(2,cfg['leave'])
                for k in range(12):
                    m=self.draw(kind)
                    task=m.service(self.sampler,c,lead,leave,angle)
                    if task is not None:
                        break
                issue.update(kind=c,lead=lead,leave=leave,angle=angle,trials=k+1)
            elif kind=='retry':
                r=None
                if self.mode=='adaptive' and self.retry:
                    r=self.retry.popleft()
                if self.mode=='fixed' and self.history:
                    r=self.history[s.key('course','repeat',self.draws-1)%len(self.history)]
                if r:
                    m=self.maps[r['source']]
                    task=m.restore(r)
                    issue['repeated']=True
            if task is None:
                m=self.draw('short')
                radius=self.sampler.choice(cfg['radii'])
                slack=0 if cfg['name']=='touch' else self.sampler.randint(0,min(6,1+radius//3))
                task=m.short(self.sampler,radius,slack)
                issue.update(radius=radius,slack=slack)
            s.check(task.source==m.name,'mixed map')
            if self.mode=='fixed' and kind!='retry':
                self.history.append(task.record())
            pairs.append((m,task))
            labels.append(issue)
        return pairs,labels

    def observe(self,groups):
        if self.mode!='adaptive':
            return
        for g in groups:
            if g['issued']['request']=='retry':
                continue
            limit=g['task']['length']+1
            if 2*sum(r['success'] and r['steps']<=limit for r in g['rides'])<len(g['rides']):
                self.retry.append(g['task'])
