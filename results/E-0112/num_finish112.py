"""M-01. Isolated N49 numerical perturbation through M1, on archived W48/R48 and U46.
Compare logits on the same recorded public observations. No action advice or new data in the policy."""
from evidence112 import *
import local112
def panel_data(mode,rule):
    home=numeric_dir()/mode
    sealed=read(home/'verified.json')
    for n,h in [('panel',sealed['panel']),('fold',sealed['fold']),(rule,sealed['outputs'][rule])]:
        require(digest(home/(n+'.json'))==h,n)
    require(read(home/'panel.json')['parent']==certified(mode)[0]['weights'],'RN49-hash')
    report=read(home/(rule+'.json'))
    require(report['file']==digest(home/(rule+'.pt')),'E50 record')
    st=torch.load(home/(rule+'.pt'),weights_only=True,map_location='cpu')['net']
    require(initial_weights(st)==report['weights'],'E50')
    return st
@torch.inference_mode()
def measure(states,reference):
    models={k:cuda_policy(v) for k,v in states.items()}
    templates=course.assess_rows('dev')
    expected={f['name']:f for f in reference}
    require(len(expected)==len(templates)==100,'dev only')
    scores={k:[] for k in models};idx=[]
    for i in range(0,len(templates),32):
        active=[course.CourseRide(r) for r in templates[i:i+32]]
        assoc={id(r):t['name'] for r,t in zip(active,templates[i:i+32],strict=True)}
        cache={};step=0
        while active:
            views=[r.view() for r in active]
            new=list(dict.fromkeys(v for v in views if v not in cache))
            if new:
                inps=batch([observation(v) for v in new],'cuda')
                block={k:n(*inps).tolist() for k,n in models.items()}
                cache.update({v:{k:vals[a] for k,vals in block.items()} for a,v in enumerate(new)})
            live=[]
            for ride,v in zip(active,views,strict=True):
                key=assoc[id(ride)]
                code=int(expected[key]['commands'][step])
                idx.append([key,step,code])
                for k,line in cache[v].items():scores[k].append(line)
                terminal=ride.step(code)[1]
                require(terminal==(step+1==len(expected[key]['commands'])),'reference boundary')
                if not terminal:live.append(ride)
                else:require(ride.record()['status']==expected[key]['status'],'reference outcome')
            active=live;step+=1
    actions=torch.tensor([v[2] for v in idx])
    qs={k:torch.tensor(x,dtype=torch.float64) for k,x in scores.items()}
    margins={k:q.topk(2).values for k,q in qs.items()}
    margins={k:v[:,0]-v[:,1] for k,v in margins.items()}
    base=next(iter(states))
    require(torch.equal(qs[base].argmax(1),actions),'reference logits')
    start=torch.tensor([s==0 for n,s,a in idx]);summary={}
    for k,q in qs.items():
        delta=(q-qs[base]).abs().max(1).values
        change=q.argmax(1)!=actions
        md=(margins[k]-margins[base]).abs()
        def agg(mask):
            return dict(size=int(mask.sum()),max_delta=float(delta[mask].max()),max_margin_delta=float(md[mask].max()),
                        min_margin=float(margins[k][mask].min()),n_changes=int(change[mask].sum()),nonzero=int((delta[mask]>0).sum()))
        summary[k]=dict(first=agg(start),later=agg(~start),changed=[v[:2] for v,c in zip(idx,change.tolist()) if c],
                        logits=fingerprint(q),margin=fingerprint(margins[k]))
    return dict(rows=len(idx),positions=sha(pack(idx)),values=summary)
def main():
    setup()
    repo=numeric_dir()
    dest=repo/'M1'/digest(Path(__file__))[:10]
    local112.HOME=dest
    enroll=dict(start={m:digest(repo/m/'verified.json') for m in ['pre','strict']},RN49=digest(repo/'boundary.json'),
             strict=profile(torch),inputs=seal_code([Path(__file__),X/'local112.py',X/'activation112.py',X/'evidence112.py']),
             rule='same U46, 95002, column 623, historical 1024. Measure all source dev steps and own outcomes')
    save(dest/'registration.json',enroll)
    states={};readouts={};rn={}
    for mode in ('pre','strict'):
        rn[mode]=certified(mode)[1]
        for rule in ('f','a'):
            key=mode+'-'+rule
            st=panel_data(mode,rule)
            states[key]=st
            readouts[key]=local112.run('M1',key,st,[623])
    stats={}
    experiments={'RN49':(rn,X/'local/RN49-pre/dev.json'),'E50':(states,checked_index()['E50'].parent/'dev/rides.json'),
                 'M1':(readouts,dest/'pre-f/dev.json')}
    require(initial_weights(states['pre-f'])==initial_weights(archival('E50')),'E50 pre')
    require(initial_weights(readouts['pre-f'])==initial_weights(archival('M1')) and all(read(dest/'pre-f/closure.json')['parts'].values()),'M1 pre')
    for tag,(nets,tape) in experiments.items():
        ref=read(tape);stats[tag]=measure(nets,ref)
        save(dest/(tag+'.json'),stats[tag])
        print(tag,[(k,v['first']['n_changes'],v['later']['n_changes'],v['first']['max_delta'],v['later']['max_delta']) for k,v in stats[tag]['values'].items()])
    out={}
    for key in readouts:
        before=action_dev(cuda_policy(states[key]),dest/key/'parent')
        after=read(dest/key/'score.json')
        comp=compare(read(dest/key/'parent/dev.json'),read(dest/key/'dev.json'))
        save(dest/key/'own.json',comp)
        out[key]=dict(parent=before,after=after,own_equal=comp['identical'],archived=read(dest/key/'closure.json')['archived_commands'],
                      effect=read(dest/key/'closure.json')['max_margin_shift'],closure=digest(dest/key/'closure.json'))
    save(dest/'verified.json',dict(trajectory={k:digest(dest/(k+'.json')) for k in experiments},control=out))
    print(name(dest),[(k,v['parent']['wins'],v['after']['wins'],v['own_equal'],v['archived']) for k,v in out.items()])
if __name__=='__main__':main()
