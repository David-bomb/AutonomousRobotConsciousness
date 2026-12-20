"""M-16/M-17: reissue only step 8193, without CUDA graph capture, from the actual admitted parents."""
import scope112
from offline112 import *
import safeexec112 as safety
import thin112 as thin
import providers112 as train
import drawproof112 as sequence
import gc
HERE=Path(__file__)
LOCATION=X/'checks/next-update'/digest(HERE)[:10]
COHORTS={'factorial':tuple('A'+i+j for i in '01P' for j in '01P'),
         'continued':('goal-count-all-extra','goal-count-one-extra','own-native-more')}
def incoming(key):
    return 'W'+key[1] if key[0]=='A' else 'W1'
def examples(key,arm):
    if key[0]!='A':return train.prep_dataset(key,arm)
    def sample(kind,code):
        if code=='0':return history_bank(kind)
        if code=='1':return now_bank(arm,kind)
        require(code=='P','bank')
        if kind=='goal':return thin.nom_bank(arm,kind)
        base=thin.nc.NATIVE_CUT
        return Samples(base/arm,kind,thin.status()[0]['detail']['before'])
    return Batch(sample('native',key[1]),sample('goal',key[2]))
def static(key):
    loc=sequence.sources(key)
    reg=read(loc/'registration.json');spec=reg['spec']
    score=read(loc/'verified.json')
    audit=sequence.LOC/(key+'.json')
    require(read(audit)['registration']==score['registration']==digest(loc/'registration.json'),'registration')
    require(read(audit)['state_origin']==incoming(key),'parent')
    for f in safety.inputs()+[safety.proof(safety.TEST)]:
        require(reg['source'][name(f)]==digest(f),'protected restore')
    for f in reg['source']:
        if f.endswith('.py'):require(reg['source'][f]==digest(D/f),'pinned code '+f)
    if not key.startswith('A'):require(spec['start']=='W8192 complete','full handoff')
    return spec
def resume(key,arm,spec):
    setup()
    loc=sequence.sources(key);root=sequence.sources(incoming(key))
    pm,st,_,_=fetch(root,arm,incoming(key)+'-8192','updates',8192)
    n=spec['sites'][0];tag=key+'-'+str(n)
    t,want=contract_of(loc,arm,tag,'updates',n)
    require(t['parent']==pm['semantic'] and t['initial']==fingerprint(st) and t['start_step']==8192,'parent components')
    m,_,log,info=fetch(loc,arm,tag,'updates',n)
    require(receipt(m)==want and st['counters']['draws']==8192*96,'clock')
    sample=examples(key,arm)
    require(sample.items==t['inputs'],'examples')
    recorded=json.loads(log.splitlines()[0])
    require(recorded['step']==8193,'next row')
    with safety.install():
        learner=Fitting(None,rate=spec['rate'])
        learner.restore(st)
        require(fingerprint(learner.state())==t['initial'],'installed')
        for q,p in zip(learner.optim.state.values(),st['adam']['state'].values(),strict=True):
            require(q['step'].data_ptr()!=p['step'].data_ptr(),'shared Adam step')
        observed={}
        hooks=first_updates(learner,observed)
        out=learner.step_once(sample)
        for hook in hooks:hook.remove()
        complete=learner.state()
    require(fingerprint(st)==t['initial'],'source modified')
    require(out==recorded,'first indices/loss/norm '+key)
    require(observed==info['probe'] and observed['before']==pm['weights'],'gradient, weights or Adam '+key)
    require(complete['counters']==dict(updates=8193,draws=8193*96) and
            complete['queue']['i']==8193 and all(int(v['step'])==8193 for v in complete['adam']['state'].values()),'advanced clock')
    require(observed['after']==net_digest(learner.net) and observed['moments']==fingerprint(learner.optim.state_dict()),'after')
    return dict(parent=pm['semantic'],initial=t['initial'],issued=out,probe=observed,next_state=fingerprint(complete),
                receipt=m['semantic'],source=digest(loc/arm/tag/'contract.json'))
def main(group):
    setup()
    labels=COHORTS[group];folder=LOCATION/group
    specs={k:static(k) for k in labels}
    paths=[HERE,Path(sequence.__file__),*safety.inputs(),safety.proof(safety.TEST)]
    for k in labels:
        paths.append(sequence.LOC/(k+'.json'))
        for label in (k,incoming(k)):
            paths.extend([sequence.sources(label)/s for s in ('registration.json','verified.json')])
    stamp=pin(folder,dict(labels=labels,archive=digest(A/'seal.json'),device=profile(torch),step=8193,
           rule='Independent eager replay of the first batch after the full W handoff. Compare with stored observations, not the next full checkpoint. No dev.'),
           paths)
    records={}
    for k in labels:
        pair=[]
        for arm in 'AB':
            pair.append(resume(k,arm,specs[k]));gc.collect()
        require(pair[0]==pair[1],'A/B diagnostic '+k)
        records[k]=save(folder/(k+'.json'),pair[0])
        print(k,pair[0]['probe']['after'][:12],pair[0]['issued']['loss'],flush=True)
    save(folder/'verified.json',dict(registration=stamp,proofs=records,cases=2*len(records)))
if __name__=='__main__':main(sys.argv[1])
