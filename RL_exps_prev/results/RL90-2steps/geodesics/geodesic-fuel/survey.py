from argparse import ArgumentParser
from collections import Counter
import time
from common import HERE,read,write,restore,legal,safe_gate
from search import walks,strict

def main():
    parser=ArgumentParser();parser.add_argument('--cap',type=int,default=400);parser.add_argument('--quota',type=int,default=12)
    parser.add_argument('--name',default='survey');parser.add_argument('--limit',type=int,default=10000)
    parser.add_argument('--per-map',type=int,default=0);arg=parser.parse_args()
    counts=Counter();by_d={};records=[];start=time.perf_counter();maps=[]
    order=read(HERE/'train-order.json')
    for name,g,old in order[:arg.limit]:
        path=HERE/'train'/(name+'.json')
        if not path.exists():continue
        rec=read(path);maps.append(g);counts['maps']+=1;had=False;changed=False
        states=rec['states']
        if arg.per_map:
            first=rec['first'][0][0] if rec['first'] else 10000000
            early=[s for s in states if s['step']<first];late=[s for s in states if s['step']>=first]
            def spaced(block):
                if len(block)<=arg.per_map:return block
                return [block[i*(len(block)-1)//(arg.per_map-1)] for i in range(arg.per_map)]
            states=spaced(early)+spaced(late)
        for state in states:
            v=restore(state['view']);pair=tuple(state['previous']);a=state['wave9'];true=set(state['truth'])
            if not safe_gate(v,5):continue
            oldq=walks(v,pair);base={i for i in legal(v) if oldq[i,0]>0};t=time.perf_counter();new,witness=strict(v,pair,arg.cap,arg.quota)
            ms=(time.perf_counter()-t)*1000
            support={i for i in legal(v) if new[i,0]!=0};rejected=base-support; recovered=support-base
            false=true-support;counts['false']+=len(false);counts['walk_false']+=len(true-base);had=True;changed|=bool(rejected)
            assert not false,(name,state['step'],false)
            d=by_d.setdefault(v.fuel_distance,Counter())
            for c in (counts,d):
                c['states']+=1;c['action_tests']+=len(legal(v));c['walk_actions']+=len(base);c['strict_actions']+=len(support)
                c['new_exclusions']+=len(rejected);c['added_support']+=len(recovered);c['states_with_new_exclusion']+=bool(rejected)
                c['unknown']+=int((new[:,0]==2).sum());c['w9_not_descent']+=a not in true
                c['w9_old_excluded']+=a not in base;c['w9_new_excluded']+=a not in support;c['w9_newly_excluded']+=a in rejected
                c['forced_singleton']+=len(support)==1;c['nodes']+=int(new[:,2].sum());c['visits']+=state['occurrences']
            records.append(dict(name=name,geometry=g,step=state['step'],d=v.fuel_distance,slack=v.fuel-v.fuel_distance,
                old=old,before_service=not rec['first'] or state['step']<rec['first'][0][0],base=sorted(base),strict=sorted(support),true=sorted(true),wave9=a,walks=oldq.tolist(),features=new.tolist(),
                witness=witness,ms=ms,visits=state['occurrences'],outcome=rec['outcome']))
        counts['maps_with_gate']+=had;counts['maps_with_new_exclusion']+=changed
    write(HERE/(arg.name+'.json'),dict(counts=counts,by_distance=by_d,maps=maps,cap=arg.cap,quota=arg.quota,seconds=time.perf_counter()-start,rows=records))
    print(arg.name,counts,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
