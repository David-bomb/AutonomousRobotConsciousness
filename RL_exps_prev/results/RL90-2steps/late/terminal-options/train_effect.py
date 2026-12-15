"""Search observable gates with real rescued/lost labels and geometry-cluster weights."""
import json
from collections import Counter
from banks import HERE,save
from common import np,prefix
from trials import maps
from effect_gate import values,NAMES

def main():
    rows=[];xs=[]
    for fn in ('causal','ordinary-train'):
        for raw in (HERE/(fn+'.jsonl')).read_bytes().splitlines():
            r=json.loads(raw);geometry=maps(r['split'])[r['index']];base=r['runs']['parent'];win=base['outcome']=='SUCCESS';common=bytes.fromhex(r['prefix'])
            for head in ('actor-mixed','actor-hybridwide','actor-firm'):
                run=r['runs'].get(head)
                if not run or not run['edits']:continue
                step,b,a=run['edits'][0];history=common+bytes.fromhex(base['actions'])[:step-len(common)];e,h=prefix(geometry,history)
                xs.append(values(e.view,h,b,a));rows.append(dict(source=fn,geometry=r['geometry'],step=step,head=head,diff=int(run['outcome']=='SUCCESS')-int(win)))
    xx=np.array(xs);np.savez_compressed(HERE/'effect-data.npz',x=xx);save(HERE/'effect-train.json',rows);menu={};details={}
    for head in ('actor-mixed','actor-hybridwide','actor-firm'):
        idx=np.array([i for i,r in enumerate(rows) if r['head']==head]);local=[rows[i] for i in idx];x=xx[idx];g=Counter(r['geometry'] for r in local)
        flags=[]
        for i in range(x.shape[1]):
            thresholds=np.unique(np.quantile(x[:,i],np.arange(.1,1.,.1)))
            for cut in thresholds:
                for left in (True,False):
                    m=x[:,i]<=cut if left else x[:,i]>cut
                    if 2<m.sum()<len(x)-2:flags.append(((i,float(cut),left),m))
        for typ,pen,depth in [('simple',2.5,1),('double',3.5,2),('union',3.5,2)]:
            w=np.array([(1 if r['diff']>0 else -pen if r['diff']<0 else -.012)*(2.5 if r['source']=='ordinary-train' else 1)/g[r['geometry']]**.6 for r in local]);active=np.ones(len(w),bool);rules=[];selected=np.zeros(len(w),bool)
            for _ in range(2 if typ=='union' else 1):
                best=(-1e9,None,None);seed=sorted(flags,key=lambda t:float(w[t[1]&active].sum()),reverse=True)[:28]
                for rule,m in seed:
                    cur=m&active;score=w[cur].sum()
                    if score>best[0]:best=(score,[rule],cur)
                    if depth==2:
                        for rule2,mm in flags:
                            both=cur&mm;score=w[both].sum()-.45
                            if score>best[0]:best=(score,[rule,rule2],both)
                if best[0]<=.2:break
                rules.append(best[1]);selected|=best[2];active&=~best[2]
            name='effect-'+head.split('-')[1]+'-'+typ;menu[name]=dict(type='effect',head=head,rules=rules)
            details[name]=dict(positives=sum(int(m and r['diff']>0) for m,r in zip(selected,local)),losses=sum(int(m and r['diff']<0) for m,r in zip(selected,local)),weighted=float(w[selected].sum()),selected=int(selected.sum()),rules=rules)
    save(HERE/'effect-rules.json',menu);save(HERE/'effect-fit.json',dict(n=len(rows),geometry=len({r['geometry'] for r in rows}),features=NAMES,results=details));print(len(rows),[(k,v['positives'],v['losses']) for k,v in details.items()],flush=True)
if __name__=='__main__':main()
