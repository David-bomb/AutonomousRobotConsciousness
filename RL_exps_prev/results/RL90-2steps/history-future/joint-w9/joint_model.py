"""Join a strict hypothetical past and the subsequent frozen W9 on that same world and phase."""
import hashlib,importlib,json,os,sys,time
from copy import copy
from functools import lru_cache
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));sys.path.insert(0,str(DIP))
paired=importlib.import_module('results.RL90-2steps.capacity-filter.paired-history.paired')
pc=importlib.import_module('results.RL90-2steps.capacity-filter.paired-history.pair_common')
core=importlib.import_module('results.RL90-2steps.belief-rollout.closed-loop-worlds.core')
history=pc.history;evidence=pc.evidence;MOVES=pc.MOVES;Status=pc.Status;w9=pc.base.w9
MODES=('wave9','old','strict-static4','strict-H1','joint-H24','raw-H24','strict-both-H24','pure-strict-H24','pure-raw-H24')
@lru_cache(8192)
def base_scores(v,old):
    return np.asarray(pc.q9(v,old),float)
def clone(e):
    c=copy(e);c._memory=copy(e._memory);return c
def restore_hypothesis(flat,v,old,phase,witness):
    if witness is None:
        e=core.simulated(flat,v,old);e.steps=phase;return e
    pos,t,word=witness;grid=tuple(flat[i:i+len(v.memory[0])].decode() for i in range(0,len(flat),len(v.memory[0])))
    e=core.Environment(core.Level('matched hypothetical origin',grid,tuple(pos),(v.position[0]+v.dx,v.position[1]+v.dy),v.fuel+t,v.health+t//2))
    assert t%2==phase and len(word)==t;prior=(None,None)
    for symbol in word:
        o=e.view;a=w9(o,prior);assert a==int(symbol)
        prior=(o.fuel_distance,o.repair_distance);e.step(MOVES[a]);assert e.status is Status.RUNNING
    assert e.view==v and prior==old and e.steps==t
    return e
def suffix(e0,old,first,handle):
    e=clone(e0);prior=old;aa=bytearray();tail=[];states=[];w=len(e.level.grid[0])
    for t in range(1,25):
        if e.status is Status.RUNNING:
            v=e.view;a=first if t==1 else w9(v,prior);prior=(v.fuel_distance,v.repair_distance);e.step(MOVES[a]);aa.append(a)
        if t in (1,8,24):
            x,y=e.position
            ok=e.status is Status.SUCCESS or (e.status is Status.RUNNING and core.native().tail(handle,y*w+x,e.fuel,e.health,e.steps%2))
            tail.append(int(bool(ok)));states.append([e.status.name,list(e.position),e.fuel,e.health,e.steps%2])
    assert tail==sorted(tail,reverse=True)
    return dict(first=first,actions=aa.hex(),tail=tail,ends=states)
def static(fields,own,alt):
    paths,support,phases=fields;value=.5*paths[1]+.3*paths[2]+.2*paths[0]
    return dict(delta=float(value[alt]-value[own]),support=support,phases=phases,action=alt if support and float(value[alt]-value[own])>.10 else own)
def static_fields(sample,own,alt):
    return {m:static(evidence.summary(sample,m),own,alt) for m in ('raw','policy')}
def evaluate(v,old,own,alt,sample):
    start=time.perf_counter();maps=sorted(sample['maps'],key=lambda z:z['sha'])
    assert len(maps)==len({w['sha'] for w in maps})
    supported=[w for w in maps if w['history']['matches']]
    chosen_strict=supported[:4];chosen_raw=maps[:4]
    union={w['sha']:w for w in [*chosen_raw,*chosen_strict]};out={}
    for key,z in union.items():
        flat=z['flat'].encode();assert hashlib.sha256(flat).hexdigest()==key
        matches=z['history']['matches'];by={}
        for match in matches:by.setdefault(match[1]%2,match)
        probe=core.simulated(flat,v,old);assert probe.view==v
        handle=core.native().open_tail(flat,len(v.memory[0]),len(v.memory));tr=[]
        try:
            for phase in (0,1):
                witness=by.get(phase);e=restore_hypothesis(flat,v,old,phase,witness)
                tr.append(dict(phase=phase,witness=witness,own=suffix(e,old,own,handle),alternative=suffix(e,old,alt,handle)))
        finally:core.native().close_tail(handle)
        out[key]=dict(orientation=z['orientation'],style=z['style'],flat=z['flat'],matches=matches,phases=sorted(by),traces=tr)
    raw=[m['sha'] for m in chosen_raw];strict=[m['sha'] for m in chosen_strict]
    prior=static_fields(sample,own,alt);prior4=static_fields({'maps':chosen_strict},own,alt)['policy']
    result=dict(own=own,alternative=alt,total=len(maps),supported=len(supported),raw=raw,strict=strict,worlds=out,prior=prior,strict_static4=prior4,
                total_matched_phases=sum(len({a[1]%2 for a in w['history']['matches']}) for w in supported),
                seconds=time.perf_counter()-start)
    result['scores']={str(width):aggregate(result,width) for width in (2,4)}
    result['actions']={str(width):decisions(result,width) for width in (2,4)}
    return result
def aggregate(r,width):
    out={}
    for kind in ('raw','strict','strict-both'):
        values=[]
        for k in r['raw' if kind=='raw' else 'strict'][:width]:
            w=r['worlds'][k];ph=w['phases'] if kind=='strict' else (0,1)
            aa=[np.asarray(w['traces'][j]['alternative']['tail'])-np.asarray(w['traces'][j]['own']['tail']) for j in ph]
            assert aa;values.append(np.mean(aa,axis=0))
        out[kind]=np.mean(values,axis=0).tolist() if values else [0.,0.,0.]
    return out
def decisions(r,width):
    s=r['scores'][str(width)];own=r['own'];alt=r['alternative']
    def decide(mode,k,anchor,pure=False):
        source='raw' if mode=='raw' else 'strict'
        if not r[source]:return own
        x=s[mode][k]
        if x>=.5:return alt
        if x<=-.5 or pure:return own
        return r['prior'][anchor]['action']
    return {'wave9':own,'old':r['prior']['policy']['action'],'strict-static4':r['strict_static4']['action'],
            'strict-H1':decide('strict',0,'policy'),'joint-H24':decide('strict',2,'policy'),
            'raw-H24':decide('raw',2,'raw'),'strict-both-H24':decide('strict-both',2,'policy'),
            'pure-strict-H24':decide('strict',2,'policy',True),'pure-raw-H24':decide('raw',2,'raw',True)}
@lru_cache(256)
def estimate(v,old):
    if not paired.applicable(v,old):return None
    own=w9(v,old);p=paired.original(v,old,own)
    if p is None:return None
    alt=int(p[0]);exact=paired.assess(v,old,own);assert exact is not None and exact['alternative']==alt;sample=exact['evidence']
    return evaluate(v,old,own,alt,sample)
@lru_cache(128)
def raw_pool(v,old):
    draws,stats=evidence.samples(v,old,4);records=[]
    for flat,orientation,style in draws:
        times,grad=evidence.world_fields(flat,v,old)
        records.append(dict(sha=hashlib.sha256(flat).hexdigest(),flat=flat.decode(),orientation=orientation,style=style,
                            history={'matches':[]},times=times,gradients=grad))
    return {'maps':records,'stats':stats}
@lru_cache(256)
def unfiltered(v,old):
    if not paired.applicable(v,old):return None
    own=w9(v,old);p=paired.original(v,old,own)
    if p is None:return None
    return evaluate(v,old,own,int(p[0]),raw_pool(v,old))
@lru_cache(2048)
def paired_horizon(flat,v,old,phase,witness,own,alt,horizon):
    e0=restore_hypothesis(flat,v,old,phase,witness);w=len(v.memory[0]);handle=core.native().open_tail(flat,w,len(v.memory))
    outcomes=[]
    try:
        for first in (own,alt):
            e=clone(e0);prior=old
            for i in range(horizon):
                if e.status is not Status.RUNNING:break
                o=e.view;a=first if i==0 else w9(o,prior);prior=(o.fuel_distance,o.repair_distance);e.step(MOVES[a])
            x,y=e.position;outcomes.append(int(e.status is Status.SUCCESS or (e.status is Status.RUNNING and bool(core.native().tail(handle,y*w+x,e.fuel,e.health,e.steps%2)))))
    finally:core.native().close_tail(handle)
    return outcomes[1]-outcomes[0]
@lru_cache(2048)
def runtime_action(v,old,own,mode):
    proposal=paired.original(v,old,own)
    if proposal is None:return own
    alt=int(proposal[0]);raw=mode in ('raw-H24','pure-raw-H24');pool=raw_pool(v,old) if raw else paired.assess(v,old,own)['evidence']
    ordered=sorted(pool['maps'],key=lambda w:w['sha'])
    chosen=(ordered if raw else [w for w in ordered if w['history']['matches']])[:4]
    if not chosen:return own
    if mode=='strict-static4':return static(evidence.summary({'maps':chosen},'policy'),own,alt)['action']
    horizon=1 if mode=='strict-H1' else 24;per_world=[]
    for world in chosen:
        matches={}
        for pos,t,word in world['history']['matches']:matches.setdefault(t%2,(tuple(pos),t,word))
        phases=(0,1) if raw or mode=='strict-both-H24' else sorted(matches)
        per_world.append(sum(paired_horizon(world['flat'].encode(),v,old,phase,matches.get(phase),own,alt,horizon) for phase in phases)/len(phases))
    delta=sum(per_world)/len(per_world)
    if delta>=.5:return alt
    if delta<=-.5 or mode.startswith('pure-'):return own
    return static(evidence.summary(pool,'raw' if raw else 'policy'),own,alt)['action']
class Controller:
    def __init__(self,mode):self.mode=mode;self.previous=(None,None)
    def scores(self,v):
        old=self.previous if v.last_move is not None else (None,None);self.previous=(v.fuel_distance,v.repair_distance)
        q=base_scores(v,old).copy();own=int(q.argmax())
        if self.mode=='wave9' or not paired.applicable(v,old):return q
        if self.mode=='old':
            z=paired.assess(v,old,own)
            if z is not None and z['fields']['policy']['selected']!=own:q[z['fields']['policy']['selected']]=q.max()+1.
            return q
        a=runtime_action(v,old,own,self.mode)
        if a!=own:q[a]=q.max()+1.
        return q
def load(blob):
    cfg=json.loads(blob)
    assert cfg['mode'] in MODES and cfg['width']==4 and cfg['threshold']==.5
    return Controller(cfg['mode'])
