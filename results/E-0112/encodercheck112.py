"""VH-01. Compare all convolution kernels and biases to the same arm's final R40 even at intermediate generations."""
from scope112 import *
import cutlist112
import latebase112 as stages,bridge112 as library
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/trunk'/digest(ENTRY)[:10]
NAMES={f'layers.{i}.{part}'for i in range(3)for part in ['weight','bias']}
def projection(net):
    tensors={k:v.detach().contiguous().cpu()for k,v in net.items()if k.startswith('layers.')}
    require(set(tensors)==NAMES and all(k in tensors or k.startswith('head.') for k in net),'structure')
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),n=v.numel(),bytes_hash=sha(v.numpy().tobytes())) for k,v in tensors.items()}
def same(x,y):
    require(set(x)==NAMES==set(y),'layer names')
    for k in sorted(x):
        require(x[k]['shape']==y[k]['shape']and x[k]['dtype']==y[k]['dtype'] and x[k]['bytes_hash']==y[k]['bytes_hash'],'encoder drift '+k)
def controls(net):
    baseline=projection(net);ignored=0
    for k in sorted(NAMES):
        for mutation in ['value','shape','precision']:
            w=dict(net);v=net[k].clone()
            if mutation=='value':v.flatten()[0]+=1
            if mutation=='shape':v=v.unsqueeze(0)
            if mutation=='precision':v=v.double()
            w[k]=v
            try:same(baseline,projection(w))
            except ValueError as exc:require(str(exc)=='encoder drift '+k,'wrong reason');ignored+=1
            else:raise ValueError('mutation accepted')
    positive={**net,'head.0.bias':net['head.0.bias']+1}
    same(baseline,projection(positive));require(ignored==18,'controls')
    return ignored
def examine(through):
    rules=stages.schedule();order=stages.NET_ORDER
    require(through in ('R45','R48','M1'),'end')
    seq=order[order.index('R40'):order.index(through)+1]
    require(seq[0]=='R40','order')
    log={};signs={};nets={};tested={}
    for k in seq:
        f=X/'late'/k;bounds=rules[k]['thresholds'][-1:]if k=='R40'else rules[k]['thresholds']
        h=digest(f/'registration.json');proof=read(f/'verified.json')
        require(proof['registration']==h and proof==read(f/'A/done.json')==read(f/'B/done.json'),'completion '+k)
        previous=signs.get(stages.PREV[k])
        for b in bounds:
            tag=k+'-'+str(b);both=[]
            for arm in 'AB':
                identity,sig=library.contract_of(f,arm,tag,budget=b)
                require(identity['branch']==tag and (previous is None or identity['parent']==previous),'parent '+tag)
                m,state,payload,details=library.fetch(f,arm,tag,identity['unit'],b)
                net=state['net'];view=projection(net)
                if k=='R40':nets[arm]=view;tested[arm]=controls(net)
                same(nets[arm],view)
                both.append(dict(trunk=sha(pack(view)),whole=m['weights'],receipt=sig,contract=sha(pack(identity)),raw=sha(payload)))
            require(both[0]==both[1],'arm mismatch '+tag)
            log[tag]=both[0];previous=sig['key']
        require(proof['proof']==sig,'closed budget '+k)
        signs[k]=previous
    require(nets['A']==nets['B'],'R40 peer')
    written=save(BASE/(through+'.json'),dict(program=digest(ENTRY),routine=digest(Path(library.__file__)),rules=sha(pack(rules)),
        endpoint=through,checks=log,distinct_policies=len({v['whole']for v in log.values()}),
        reference=nets,changed_controls_rejected=tested,parameters=sum(t['n']for t in nets['A'].values()),
        limit='Registered cut points only. Each arm checked against its own R40. No inference about unrecorded intermediate steps.'))
    print(name(BASE),through,len(log),len({v['whole']for v in log.values()}),written)
if __name__=='__main__':examine(sys.argv[1])
