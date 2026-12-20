"""M-18. Strictly on-policy LLDS. Freeze the reference policy's scores in
the exact numerical batch layout of each optimization step. Same token_loss.
No change to the registered historical comparisons. This is a separate control.
"""
from scope112 import *
import hinge112 as witness
import stream112 as stream,providers112 as exp
import copy,torch,zlib
HERE=Path(__file__)
WORK=X/'checks/aligned-reference'/digest(HERE)[:10]
OLD=exp.PROVIDERS/witness.KEY
P=witness.ROOT/'verified.json'
BASE=exp.parent_point(witness.KEY)
def train_group(l,paths,advantages,issued,*,loss='llds'):
    # Do not silently use the current weights in place of a genuinely older policy.
    require(loss=='llds'and stream.net_digest(l.net)==issued,'requires the same policy used for rollout')
    require(len(paths)==len(advantages)>0 and all(paths),'one complete group')
    require(not any(isinstance(v,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.modules.dropout._DropoutNd))
                    for v in l.net.modules()),'requires a deterministic network')
    width=l.cfg['batch'];require(width==48,'training width')
    total=sum(map(len,paths));rows=[];batches=[];kept=0
    for p,a in zip(paths,advantages,strict=True):
        if a>=0:kept+=len(p)
        w=total/(len(paths)*len(p))
        rows.extend((*record,a,w)for record in p)
    saved=stream.fingerprint(stream.globals_rng())
    issued_order=copy.deepcopy(l.rng)
    with torch.no_grad():
        for _ in range(2):
            issued_order.shuffle(rows)
            for i in range(0,total,width):
                block=rows[i:i+width]
                ref,old=exp.objectives.logps(l,block)
                require(torch.isfinite(ref).all().item(),'bad reference')
                batches.append((block,ref.detach().clone(),old))
    require(stream.fingerprint(stream.globals_rng())==saved and stream.net_digest(l.net)==issued,'reference changed RNG or model')
    stats=[];proof={}
    for i,(block,ref,sampled)in enumerate(batches):
        score,old=exp.objectives.logps(l,block)
        require(torch.equal(sampled,old),'rollout changed')
        if not i:
            require(torch.equal(score.detach(),ref),'changing scores before first update')
            proof.update(original=witness.numbers(score-sampled),aligned=witness.numbers(score-ref))
        adv,weight=score.new_tensor([v[3:]for v in block]).T
        value,fraction=exp.objectives.token_loss(loss,score,ref,adv,weight,total/max(1,kept))
        l.optim.zero_grad(set_to_none=True);value.backward()
        if not i:proof['gradient']=stream.fingerprint({k:p.grad for k,p in l.net.named_parameters()})
        stats.append((float(value.detach()),float(fraction),exp.objectives.update(l)))
        if not i:proof['after']=stream.net_digest(l.net)
    l.rng.setstate(issued_order.getstate())
    proof.update(first=stats[0],updates=len(stats),later_nonzero=sum(v[-1]>0 for v in stats[1:]),
                 end=stream.net_digest(l.net),adam=stream.fingerprint(l.optim.state_dict()),rng=stream.fingerprint(l.rng.getstate()))
    return stats,proof
def experiment(meta,st,layout,opts,aligned,original):
    q,rows=exp.before16(layout,opts)
    l=stream.new_learner(st['net'],opts)
    require(stream.net_digest(l.net)==meta['weights'] and not l.optim.state,'initial')
    initial=stream.fingerprint(stream.full(l,q,{}))
    require(initial==original['identity']['before'],'baseline')
    limit=6;results={};collect=exp.fast112.Forward(l)
    def draw(learner,task,n):
        nonlocal issued
        issued=stream.net_digest(learner.net)
        return collect(learner,task,n)
    def fit(learner,paths,a,kind):
        require(kind=='llds'and issued==stream.net_digest(learner.net)and len(paths)==32,'on-policy')
        if aligned:
            stats,stats0=train_group(learner,paths,a,issued)
            results[q.i]=stats0
            return stats
        if q.i in (5,6):
            require(not any(a),'zero advantage')
            start=stream.fingerprint(stream.capture(learner))
            clone=copy.deepcopy(learner)
            require(all(p.data_ptr()!=z.data_ptr() for p,z in zip(clone.net.parameters(),learner.net.parameters(),strict=True)),'independent check')
            require(stream.fingerprint(stream.capture(clone))==start,'different copy')
            stats,probe=train_group(clone,paths,a,issued)
            require(start==stream.fingerprint(stream.capture(learner)),'mutated original')
            ref=read(P)['probes'][str(q.i)]
            require(probe['after']==ref['zero_gradient_adam']['weight']and stats[0][0]==stats[0][-1]==0.,'Adam-only step')
            require(probe['original']==ref['training_shape']and not probe['aligned']['neg']and not probe['aligned']['pos'],'score calibration')
            probe['former_norm']=ref['norms'][-1]
            results[q.i]=probe
        truth=exp.objectives.fit(learner,paths,a,kind)
        if q.i in (5,6):
            require(learner.rng.getstate()==clone.rng.getstate() and learner.updates==clone.updates,'same index order and steps')
            require(len(truth)==len(stats)and truth[0][-1]==probe['former_norm'],'control')
        return truth
    issued=None
    handle=stream.NS['training_temperature'](l.net,opts.get('temperature',.25))
    try:out,start=stream.sample_groups(l,q,{},opts,rows,collect=draw,fit=fit,limit=limit)
    finally:
        if handle:handle.remove()
    require(len(out)==limit and q.i==limit,'scope')
    return out,dict(initial=initial,probes=results,first=start,measure=sha(pack(out)),
              total=out[-1]['commands'],updates=out[-1]['updates'],wins=sum(t['wins']for t in out),
              final=stream.fingerprint(stream.full(l,q,{})),weights=stream.net_digest(l.net))
def prep():
    d=read(P)
    require(d['registration']==digest(P.parent/'registration.json')and d['groups']==6,'witness')
    spec=dict(stage='LLDS M18, no descendant',exposure='same issued weights, shuffle twice on copy, evaluate before update, repeat scored batch layout',
        horizon=6,comparison='same input from parent, fixed-history 5/6 and separate free trajectory',reference=d['record'],
        layout=read(exp.LAYOUT/'verified.json')['raw'],source=exp.pair_input(BASE),seed=95002,cohort=witness.TAG)
    exp.paired_register(WORK,spec,[HERE,P,Path(witness.__file__),*exp.P_CODE,OLD/'registration.json',OLD/'verified.json'])
def run(arm):
    exp.setup()
    reg,spec=exp.registered_spec(WORK)
    obs=exp.own_input(WORK,arm,[*exp.packed_parent(BASE,arm),*exp.parent_files(OLD,arm,witness.TAG),
            *exp.layout_files(arm),P,OLD/'verified.json',*exp.peer_inputs(WORK,['complete'])])
    m,st=exp.source_receipt(BASE,arm)[:2]
    require(exp.receipt(m)==spec['source'],'wrong parent')
    maps,d=exp.bundle(exp.LAYOUT,arm);require(d['raw']==spec['layout'],'course')
    u,_,tape,p=exp.fetch(OLD,arm,witness.TAG,'groups',65536)
    cfg=u['identity']['config'];ref=[json.loads(line)for line in tape.splitlines()[:6]]
    require(sha(pack(ref))==spec['reference'],'witness tape')
    x,old=experiment(m,st,maps,cfg,False,u)
    require(old['first']==p['probe']and x==ref and old['final']==read(P)['last_state'],'historical prefix')
    y,new=experiment(m,st,maps,cfg,True,u)
    require(old['initial']==new['initial']and x[0]['rides']==y[0]['rides'],'changed initial protocol')
    equal_first=old['first']['gradient']==new['first']['gradient']
    order=next((l['group']for l,r in zip(x,y,strict=True)if l['task']!=r['task']),None)
    rolled=next((l['group']for l,r in zip(x,y,strict=True)if l['rides']!=r['rides']),None)
    require(all(v['aligned']['zero']==v['aligned']['n']for v in new['probes'].values()),'unaligned score')
    require(exp.receipt(m)==spec['source'],'donor')
    root=WORK/arm
    report=dict(registration=reg,fixed=old,aligned=new,first_gradient_equal=equal_first,first_changed_map=order,
        first_changed_group=rolled,tape=save(root/'observations.z',zlib.compress(pack(y),5)))
    report=json.loads(pack(report))
    save(root/'read-set.json',sorted(obs))
    save(root/'done.json',report);exp.wait_peer(WORK,arm,'complete',report)
    print(name(WORK),new['total'],new['updates'],new['wins'],rolled,order,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='run':prep();exp.run_pair(HERE,WORK,[])
    else:run(sys.argv[1])
