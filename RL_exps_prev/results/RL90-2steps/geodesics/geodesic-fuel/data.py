"""Balanced train-only snapshot survey; direct comparison to hidden downhill labels is offline."""
from argparse import ArgumentParser
from collections import Counter
from common import HERE,read,write,restore,safe_gate,q9
from features import evidence,features

def spaced(z,n):return z if len(z)<=n else [z[i*(len(z)-1)//(n-1)] for i in range(n)]
def main():
    p=ArgumentParser();p.add_argument('--limit',type=int,default=398);arg=p.parse_args();folder=HERE/'supervision'
    for idx,(name,geo,prior) in enumerate(read(HERE/'train-order.json')[:arg.limit]):
        raw=HERE/'train'/(name+'.json');out=folder/(name+'.json')
        if not raw.exists() or out.exists():continue
        trip=read(raw);first=trip['first'][0][0] if trip['first'] else 10000000
        states=spaced([z for z in trip['states'] if z['step']<first],42)+spaced([z for z in trip['states'] if z['step']>=first],22)
        rows=[];count=Counter()
        for z in states:
            v=restore(z['view']);prev=tuple(z['previous']);a=z['wave9'];truth=set(z['truth'])
            if not safe_gate(v,5):continue
            e=evidence(v,prev);legal,m,g,j,cert,base,simple,final=e
            assert truth<=set(final),(name,z['step'],truth,final)
            count['states']+=1;count['walk_possible']+=len(base);count['simple_possible']+=len(simple);count['joint_possible']+=len(final)
            count['new_simple']+=len(set(base)-set(simple));count['new_joint']+=len(set(simple)-set(final))
            count['wave9_old_off']+=a not in base;count['wave9_simple_extra']+=a in base and a not in simple
            count['wave9_joint_extra']+=a in simple and a not in final;count['wave9_wrong']+=a not in truth
            count['joint_unknown']+=sum(j[k,0]==2 for k in simple) if j is not None else 0
            if len(base)<2 and len(simple)<2:continue
            q=q9(v,prev);assert int(q.argmax())==a
            x=features(v,prev,q,e)
            rows.append(dict(step=z['step'],before=z['step']<first,df=v.fuel_distance,slack=v.fuel-v.fuel_distance,
                previous=prev,wave9=a,true=sorted(truth),walk=base,simple=simple,joint=final,x=x))
        count={k:int(v) for k,v in count.items()};write(out,dict(name=name,geometry=geo,prior=prior,counts=count,rows=rows))
        if (idx+1)%25==0:print('supervision',idx+1,flush=True)
if __name__=='__main__':main()
