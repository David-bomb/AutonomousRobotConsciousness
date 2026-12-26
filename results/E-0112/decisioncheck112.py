"""M-05. Audit actual decision signals separately from generic sampler diagnostics."""
from relabelcheck112 import *
import math,collections
DEST=X/'checks/choice-loss'/digest(Path(__file__))[:10]
ROOT=X/'roads/decision'
def verify(tag):
    material,book=ge.paired(X/'roads/decision-bank')
    reg=read(ROOT/'registration.json')['spec']
    require(reg['material']==book and book['detail']['gate'] and book['detail']['nominal'],'budget')
    cases={v['id']:v for v in material['cases']};require(len(cases)==360,'inventory')
    trial,m,tape,g=tandem(ROOT,tag)
    spec=m['identity'];key=tag.rsplit('-',1)[0];b=spec['budget']
    prior=reg['start']
    plans=reg['registered'][key]
    i=next(i for i,v in enumerate(plans) if v['budget']==b)
    if i:prior=tandem(ROOT,key+'-'+str(plans[i-1]['budget']))[0]['key']
    require(spec['parent']==prior and spec['options']['material']==book['raw'],'transfer')
    enum=spec['config']['course']=='decision-eight'
    group_data=[];counts=collections.defaultdict(collections.Counter);top=collections.Counter()
    steps=updates=0;bad=0;peak=0;decisions=0;applied=0
    for j,row in enumerate(map(json.loads,tape.splitlines()),1):
        require(j==row['group'] and row['accepted'] and len(row['adv'])==32,'size')
        task=row['task'];source=cases[task];r=material['rows'][task];pos=len(source['prefix']);ride=row['rides']
        require(source['kind']==row['kind']or row['kind']=='retry','schedule')
        require(len(ride)==32 and len({q['decision']['seed']for q in ride})==1,'starts')
        actions=[];weights=[];values=[];probs=[];adv=[]
        for n,rec in enumerate(ride):
            d=rec['decision'];a=d['action'];s=rec['commands']
            require(s.startswith(source['prefix']) and int(s[pos])==a and d['at']==pos and 0<=a<8,'issued')
            if enum:require(a==n%8,'enumeration')
            path,gain=replay(r,s,rec);steps+=len(s)
            actions.append(a);weights.append(d['weight']);values.append(gain);probs.append(math.exp(d['logp']));adv.append(d['advantage'])
        require(abs(sum(weights)-1)<1e-6 and min(weights)>=0,'mass')
        if enum:
            tot=sum(probs);require(abs(tot-4)<5e-6 and all(abs(v-a/tot)<1e-6 for v,a in zip(weights,probs)),'policy')
        else:require(set(weights)=={1/32},'uniform empirical')
        shift=[v-values[0]for v in values]
        mu=math.fsum(w*v for w,v in zip(weights,shift));sd=math.sqrt(math.fsum(w*(v-mu)**2 for w,v in zip(weights,shift)))
        # Count residuals in original return units, not normalized advantages when sd is very small.
        discrepancy=max(abs(a*(sd+1e-4)-(z-mu))for z,a in zip(shift,adv))
        peak=max(peak,discrepancy)
        require(discrepancy<2e-6,'weighted centering')
        signal=any(v!=0 for v in adv)
        alias=any(float(v)!=float(t) for v,t in zip(adv,row['adv']))
        bad+=int(alias);decisions+=len(adv)
        updates+=row['applied'];applied+=bool(row['applied'])
        require(steps==row['commands'] and updates==row['updates'],'actual steps')
        k=source['kind'];counts[k].update(groups=1,rides=len(ride),nonzero=signal,distinct=len(set(actions)),wins=row['wins'],
            different_generic=alias,commands=sum(u['steps']for u in ride),prefix=32*pos,weighted_return=sum(a*v for a,v in zip(weights,values)))
        top.update(groups=1,episodes=len(ride),enum=enum,weighted_nonzero=signal,
                   update_batches=bool(row['applied']),positive_gradient=bool(any(row['norms'])))
        group_data.append(dict(task=task,index=j,kind=k,effective=sha(pack(adv)),generic=sha(pack(row['adv'])),
                               actions=actions,weights=weights,residual=discrepancy))
    require(steps==m['end']['commands'] and updates==m['end']['updates'] and b<=steps,'end')
    record=dict(code=digest(Path(__file__)),reg=digest(ROOT/'registration.json'),key=trial['key'],view=book['raw'],effective=save(DEST/(tag+'.z'),zlib.compress(pack(group_data))),
        checked=decisions,different_diagnostics=bad,max_residual=peak,commands=steps,updates=updates,measured=counts,totals=top,
        scope='Decision loss consumes records[].decision advantage/weight. Generic group statistic is not the differentiated argument.')
    save(DEST/(tag+'.json'),record)
    print(tag,top,steps,updates,bad,peak,flush=True)
if __name__=='__main__':
    for key in read(ROOT/'registration.json')['spec']['order']:
        tag=key+'-'+sys.argv[1]
        if len(sys.argv)>2 and sys.argv[2]not in key:continue
        verify(tag)
    print(name(DEST))
