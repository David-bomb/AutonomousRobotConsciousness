"""M-39. Verify saved scores without invoking any optimizer or simulator."""
from scope112 import *
import cutlist112
import inspect
import mass112 as mathcheck
import liveorigin112 as later
import phasefit112 as fit
import shape112 as shape
import torch
import numpy as np
from unittest.mock import patch
ENTRY=Path(__file__)
OUT=X/'checks/policy-value'/digest(ENTRY)[:10]
OPTIONS=('A47','S47','N49','continuations')

def location(code,arm):
    alt=code=='continuations';k='N49'if alt else code
    if arm=='hist':
        if alt:
            home=later.g.M09BASE
            return k,home,home/'W48'
        home=X/'checks/shapes'/digest(Path(shape.__file__))[:10]/k
    elif alt:home=later.RUN
    else:home=shape.WAY/k
    return k,home,home

def contract(code,arm):
    k,base,target=location(code,arm);alt=code=='continuations'
    ok=read(base/'verified.json');reg=digest(base/'registration.json')
    require(ok['registration']==reg,'wrong base')
    b,=shape.schedule()[k]['thresholds']
    folder=target/arm/(k+'-'+str(b))
    spec=read(folder/'contract.json')
    require(spec['registration']==reg and spec['stage']==k and spec['budget']==b,'binding')
    res=fit.read_fit(folder,spec);m,state,tape,facts=res
    if arm=='hist':
        if alt:
            saved=read(target/'verified.json')
            require(saved['registration']==reg,'wrong continuation')
            promise=saved['data'][k]['receipt']
        else:promise=ok['report'][str(b)]['proof']
        parent=shape.history_parent(shape.PREV[k])
    else:
        require(ok==read(base/arm/'done.json'),'wrong side')
        promise=ok['endpoints'][k]['signature'] if alt else ok['proof']
        parent=shape.source_receipt(shape.pathspec(shape.PREV[k]),arm)
        require(spec['inputs']['units']==shape.own_units(arm),'different T46')
    require(shape.receipt(m)==promise and m['identity']==spec and spec['parent']==parent[0]['semantic'] and
            spec['initial']==shape.initial_weights(parent[1]['net']),'changed snapshot')
    rows=[json.loads(line)for line in tape.splitlines()]
    require(len(rows)==b and [v['step']for v in rows]==list(range(1,b+1)) and
            rows[-1]['learned']==shape.fingerprint(state['learned']),'stored coordinates')
    return parent,spec,state,rows,promise

def scores(context,k,learned):
    args=inspect.getclosurevars(context.step).nonlocals
    if k=='N49':
        spec=args['spec'];v,=args['values'];a=v['a'];b=v['b'];r,=v['reward']
        theta=learned['theta'].cuda() if learned else args['theta']
        q=spec.predict(v,theta)
        score=spec.loss.__globals__['score'];temp=spec.loss.__globals__['T']
        require(torch.equal(-spec.loss([v],theta,'eachnativefull'),score(q,a,b,r,temp=temp)),'tune rule')
    else:
        az=args['az'];a,b,r=args['args']
        gain=learned['gain'].cuda() if learned else args['gain']
        q=az.change(args['x'],args['h'],args['net'],az.delta_from(args['project'],args['idx'],gain))
        score=az.score;temp=args['temp']
    return q.detach(),a,b,r,temp,score

def measure(code,arm):
    k,base,target=location(code,arm)
    alt=code=='continuations'
    parent,spec,state,records,promise=contract(code,arm)
    vals=spec['inputs']
    z,mat,src=shape.train_arrays(k,arm,alt)
    which='continuations' if alt else ('W48' if k=='N49' else k)
    _,tapes,basis=shape.canonical(which,arm)
    require(shape.act.summary_tensor(z)==vals['panel'] and vals['target']==src and
            vals['source']==('W48' if alt else 'native'),'data link')
    ctx=shape.shape_context(k,parent[1]['net'],z,mat,vals['units'],vals['rule'],side=vals['source'])
    require(pack(ctx.data)==pack(vals['data']),'preparation')
    which_row=z['step'].numpy()==0
    starts=np.flatnonzero(which_row);ends=np.r_[starts[1:],len(which_row)]-1
    lengths=np.array([v['steps']for v in tapes])
    compressed=lengths>ends-starts+1
    y=np.array([v['actual_return']for v in tapes],dtype='f4')
    require(np.all(lengths>=ends-starts+1) and not y[compressed].any() and np.array_equal(
        mat['targets'][ends,z['action'][ends].numpy()],y) and len(y)==960,'greedy tail')
    info={'states':len(which_row),'masked':int((~mat['mask']).sum()-len(which_row)),'measured':int(mat['mask'].sum()),
        'successful_measured':int((mat['raw']>0).sum()),'omitted_success':int(((mat['raw']>0)&(mat['targets']==0)).sum()),
        'greedy_wins':int((y>0).sum()),'truncated_greedy':int(compressed.sum()),'actor_mismatch':ctx.data['mismatch']}
    result={};per_map={}
    for phase in ('start','end'):
        post=phase=='end'
        with torch.no_grad():q,a,b,r,temp,score=scores(ctx,k,state['learned'] if post else None)
        require(torch.equal(r.cpu(),torch.from_numpy(mat['targets'])) and torch.equal(a.cpu(),z['action']) and
                np.array_equal(b.cpu().numpy(),starts[z['index'].numpy()]),'action or segment')
        m,gradient,by=mathcheck.independent(q.cpu().numpy(),a.cpu().numpy(),which_row,z['won'].numpy(),mat['mask'],
                mat['raw'],mat['targets'],temp,k=='S47')
        check=mathcheck.compare(score,q,a,b,r,temp,m['optimized'],gradient)
        if not post:require(check['float32']['value']==-records[0]['loss'],'first saved loss')
        net=state['net'] if post else parent[1]['net']
        actual=shape.shape_model(None,net).head(z['head'].cuda())
        require(torch.allclose(q,actual,atol=2e-5),'materialization')
        turn=int((q.argmax(1)!=actual.argmax(1)).sum())
        m['cycle_stopped_mass']=float(by['term_loss'][compressed].sum()/960)
        result[phase]=dict(logits=shape.record(q),temperature=temp,stats=m,check=check,
            difference_from_materialized_f32=float((actual-q).abs().max()),changed_by_materialization=turn)
        per_map[phase]={name:[float(w[i])for w in by.values()]for i,name in enumerate(t['name']for t in tapes)}
        require(len(per_map[phase])==960,'task key')
    require(shape.initial_weights(state['net'])==promise['weights'],'write through')
    return dict(training=promise,initial=spec['initial'],loss=records[0]['loss'],cases=info,fields=list(by),results=result,by_task=per_map)

def run(subject,keys):
    require(subject in ('hist','live')and set(keys)<=set(OPTIONS),'mode')
    shape.setup()
    require(read(mathcheck.OUT/'checks.json')==mathcheck.fixture(),'fixture')
    def blocked(*a,**kw):raise RuntimeError('No updates or simulation in score check')
    source=[ENTRY,mathcheck.HERE,Path(fit.__file__),Path(shape.__file__),Path(cutlist112.__file__),X/'forkpanel112.py',X/'reencode112.py',
           shape.TRACE/'late110.py',F/'service_azimuth46.py',F/'service_radial47.py',F/'service_turntune48.py']
    with patch.object(torch.optim.Adam,'step',blocked),patch.object(shape.course.CourseRide,'step',blocked):
        for code in keys:
            arms=['hist'] if subject=='hist' else ['A','B']
            k,base,target=location(code,arms[0])
            dest=OUT/subject/code
            stuff=source+[base/'registration.json',base/'verified.json',mathcheck.OUT/'checks.json']
            reg=shape.pin(dest,dict(key=code,arms=arms,device=shape.profile(torch),
                scope='First departure from a finite stored sequence, then its recorded deterministic continuation. Not rollout performance.',
                misses='Unmeasured actions bounded by [0,1]. Recorded but excluded rewards added only in the known return statistic.',
                numerics='Independent per-route f64 dynamic program and logit derivative versus the original score, no optimizer updates.'),stuff)
            records={};summary=None
            for arm in arms:
                shape.setup()
                r=measure(code,arm)
                stamp=save(dest/(arm+'.json'),r)
                if records:require(stamp==records[arms[0]],'different A and B')
                records[arm]=stamp
                summary={k:v for k,v in r.items()if k!='by_task'}
            print(name(dest),save(dest/'verified.json',dict(records=records,registration=reg,**summary)),
                  {p:[round(v['stats'][c],8)for c in ('optimized','known_reward','max_if_all_unknown_win')]for p,v in r['results'].items()},flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
