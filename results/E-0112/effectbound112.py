"""M-39. Bound the before/after change by keeping each unobserved action's return fixed within a stage."""
from scope112 import *
import cutlist112
import policyvalue112 as saved
from collections import Counter
import itertools, numpy as np, torch
from unittest.mock import patch
ENTRY=Path(__file__)
OUT=X/'checks/score-bounds'/digest(ENTRY)[:10]

def extrema(d):
    return float(np.minimum(d,0).sum()),float(np.maximum(d,0).sum())

def example():
    delta=np.array([.037,-.06,.01,-.002,0,.005])
    values=[delta@p for p in itertools.product((0.,1.),repeat=len(delta))]
    lo,hi=extrema(delta)
    require(abs(lo-min(values))<1e-14 and abs(hi-max(values))<1e-14,'endpoint minimizers')
    return dict(cases=len(values),lower=lo,upper=hi)

def split(q,a,begins,mask,taken,t,temp):
    vn=(q.astype('f8')/temp)
    shifted=vn-vn.max(axis=1,keepdims=True)
    logs=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    ix=np.arange(len(a));ends=np.r_[begins[1:],len(a)]
    stay=logs[ix,a]
    unique=np.exp(logs)
    first_hits=unique.copy()
    differs=q.argmax(1)!=a
    choices=q.argmax(1)
    counter=Counter();traces=[]
    for i,(l,r) in enumerate(zip(begins,ends,strict=True)):
        first_hits[l+1:r]*=np.exp(np.cumsum(stay[l:r-1]))[:,None]
        changes=np.flatnonzero(differs[l:r]);j=l+changes[0] if len(changes) else r-1
        winner=bool(t[r-1,a[r-1]]>0)
        if not len(changes):status='no_change'
        elif not mask[j,choices[j]]:status='unknown'
        elif taken[j,choices[j]]>0:status='retained' if winner else 'rescued'
        else:status='measured_failure'
        counter[('win/'if winner else 'failure/')+status]+=1
        traces.append([int(j-l) if len(changes)else None,status,int(choices[j])])
    first_hits[ix,a]=0
    return np.where(mask,0.,first_hits),dict(counter),traces

def paired(code,arm):
    key,base,folder=saved.location(code,arm)
    subject='hist'if arm=='hist'else'live'
    p=saved.OUT/subject/code
    v=read(p/'verified.json')
    require(v['registration']==digest(p/'registration.json')and v['records'][arm]==digest(p/(arm+'.json')),'previous measurement')
    parent,spec,state,logs,promise=saved.contract(code,arm)
    require(v['training']==promise,'bound to other training')
    vals=spec['inputs']
    z,mat,src=saved.shape.train_arrays(key,arm,code=='continuations')
    require(saved.shape.act.summary_tensor(z)==vals['panel']and src==vals['target'],'wrong tables')
    ctx=saved.shape.shape_context(key,parent[1]['net'],z,mat,vals['units'],vals['rule'],side=vals['source'])
    beg=np.flatnonzero(z['step'].numpy()==0)
    require(len(beg)==960 and beg[0]==0,'episode order')
    stages={}
    for phase in ('start','end'):
        with torch.no_grad():q,a,b,r,temp,score=saved.scores(ctx,key,state['learned'] if phase=='end' else None)
        x=v['results'][phase];s=x['stats']
        require(x['logits']==saved.shape.record(q) and x['temperature']==temp and x['changed_by_materialization']==0,'materialized actions')
        miss,classes,obs=split(q.cpu().numpy(),a.cpu().numpy(),beg,mat['mask'],mat['raw'],r.cpu().numpy(),temp)
        require(abs(miss.sum()/960-s['unmeasured_on_win']-s['unmeasured_on_loss'])<1e-12 and sum(classes.values())==960,'unknown mass')
        stages[phase]=(miss,s,classes,obs)
    (u,s,x,old),(v_,e,y,new)=stages.values()
    change=(v_-u)/960
    known_delta=e['known_reward']-s['known_reward']
    dmin,dmax=extrema(change)
    l=known_delta+dmin;h=known_delta+dmax
    require(l>=known_delta-u.sum()/960-1e-12 and h<=known_delta+v_.sum()/960+1e-12,'loose bounds')
    by=read(p/(arm+'.json'));ix=by['fields'].index('known_reward')
    names=[r['name'] for r in saved.shape.canonical(('continuations' if code=='continuations' else 'W48') if key=='N49' else key,arm)[1]]
    require(len(set(names))==960 and set(names)==set(by['by_task']['start'])==set(by['by_task']['end']),'rows')
    ids={};sums=np.zeros(2,dtype='f8')
    for i,(a,b) in enumerate(zip(beg,np.r_[beg[1:],len(u)],strict=True)):
        name_=names[i]
        measured=by['by_task']['end'][name_][ix]-by['by_task']['start'][name_][ix]
        limits=[measured+z for z in extrema(change[a:b]*960)]
        ids[name_]=dict(first=[old[i],new[i]],change=measured,limits=limits)
        sums+=limits
    require(np.max(np.abs(sums/960-(l,h)))<1e-12,'per-task bounds')
    return dict(measure=digest(p/'verified.json'),optimized=e['optimized']-s['optimized'],known=known_delta,
        bounds=[l,h],uncertainty=[dmin,dmax],first=[x,y],maps=ids)

def run(subject,keys):
    require(subject in ('hist','live')and set(keys)<=set(saved.OPTIONS),'mode')
    saved.shape.setup()
    def blocked(*a,**kw):raise RuntimeError('No updates or simulation in score check')
    cases=example()
    with patch.object(torch.optim.Adam,'step',blocked),patch.object(saved.shape.course.CourseRide,'step',blocked):
        for k in keys:
            dest=OUT/subject/k
            src=saved.OUT/subject/k/'verified.json'
            reg=saved.shape.pin(dest,dict(subject=subject,key=k,assumption='Same stored prefix, action and fixed follow-up, one unknown reward in [0,1] per missing cell.',
                diagnostic='Argmax until first change then stored continuation. Not a new greedy run.',corner_checks=cases),
                [ENTRY,saved.ENTRY,saved.mathcheck.HERE,Path(cutlist112.__file__),src])
            records={}
            for arm in (['hist']if subject=='hist'else ['A','B']):
                saved.shape.setup();result=paired(k,arm)
                data=save(dest/(arm+'.json'),result)
                require(not records or data==records['A'],'paired agreement')
                records[arm]=data
            view={q:v for q,v in result.items() if q!='maps'}
            print(name(dest),save(dest/'verified.json',dict(registration=reg,arms=records,**view)),view['known'],view['bounds'],flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
