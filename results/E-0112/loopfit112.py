"""M-11. Verify actual exposures of repeated public states under stochastic GRPO on the new D25 tape."""
from sources112 import *
import loops112
from fractions import Fraction
def go():
    torch.set_num_threads(1)
    root=X/'checks/training-loops'/digest(Path(__file__))[:10]
    spec=read(HEAD/'A'/tag(D25,131072)/'contract.json')
    m,state,tape,info=verified_end(HEAD,'A',D25,131072)
    meta=verified_end(HEAD,'B',D25,131072)
    require(receipt(meta[0])==receipt(m) and tape==meta[2],'identical groups')
    cfg=spec['config']
    require(cfg['course']=='retry-16-groups' and cfg['group']==4 and cfg['starts_per_batch']==16,'width')
    layout,rec=bundle(LAYOUT,'A')
    sch,rows=configure(cfg,layout,None)
    entry=pin(root,dict(train=spec,ledger=receipt(m),source=rec['raw'],history='No new actions, compare every stored step with input history and exact group weight.'),
        [Path(__file__),Path(loops112.__file__),V/'pooled_groups.py',e(94)/'policy_impl.py',e(101)/'course.py',X/'stream112.py',HEAD/'registration.json'])
    totals=Counter();hist=[];exposure=0.;last=0;slots=[]
    for group in map(json.loads,tape.splitlines()):
        tid=group['task'];r=rows[tid]
        require('train' in r['name'] and len(group['rides'])==4 and group['accepted'],'source')
        x=Counter()
        for rec,adv in zip(group['rides'],group['adv'],strict=True):
            sim=course.CourseRide(r)
            seen={};alternate=0
            for j,c in enumerate(rec['commands']):
                key=loops112.key(sim.view())
                if key in seen and c not in seen[key]:alternate+=1
                seen.setdefault(key,set()).add(c)
                done=sim.step(int(c))[1]
                require(done==(j+1==rec['steps']),'early stop')
            require(sim.record()==rec,'stored commands')
            n=rec['steps'];reduced=n-len(seen)
            # Pooled GRPO accumulates groups/(paths*length) for each token, before advantage and clipping.
            weight=Fraction(1,4*n)
            require(n*weight==Fraction(1,4),'per path')
            x.update(steps=n,rides=1,repeats=reduced,distinct=len(seen),revisiting=int(bool(reduced)),changed=alternate,
               revisited_success=int(reduced>0 and rec['success']),success=int(rec['success']),service=rec['refuels']+rec['repairs'])
            if adv!=0:
                x.update(adv_nonzero=n,repeat_nonzero=reduced,nonzero_rides=1)
                exposure+=float(reduced*weight)
            slots.append(n)
        if group['applied']:
            size=len(slots)//4
            require(1<=size<=16 and 2*size==group['applied'],'block')
            segments=NS['partition']([[None]*n for n in slots],random.Random(95002+last),size)
            flat=sorted(v for s in segments for v in s)
            require(flat==[(i,j)for i,n in enumerate(slots)for j in range(n)],'multiset')
            slots.clear();last+=1
        hist.append(dict(task=tid,idx=group['group'],measures=x));totals.update(x)
    require(totals['steps']==m['end']['commands'] and not slots,'volume')
    summary=dict(registration=entry,blocks=last,inputs=totals,nonzero_repeat_fraction=4*exposure/totals['nonzero_rides'] if totals['nonzero_rides'] else None,
                 history=save(root/'groups.json',hist),rule='No policy rank in training collection. No service-count term. Repeated input-action tokens share path mass with other time steps.')
    save(root/'verified.json',summary)
    print(name(root),summary)
if __name__=='__main__':go()
