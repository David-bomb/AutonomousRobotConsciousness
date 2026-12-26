"""M-05. Conditional branch diagnostics. Never pool benefits on separate tasks silently."""
from scope112 import *
import numpy as np,zlib
from collections import Counter,defaultdict
def split_choices(items):
    counts=defaultdict(Counter);gains={}
    for z in items:
        case=z['case']
        old=np.asarray(z['old_logp'])
        greedy=int(old.argmax())
        r=np.array([p['actual_return'] for p in z['records']]).reshape(4,8)
        rows=[]
        for i,(tr,ho) in enumerate(((r[:2],r[2:]),(r[2:],r[:2]))):
            m=tr.mean(0)
            top=np.flatnonzero(m==m.max())
            win=int(max(top,key=lambda k:old[k]))
            require(win==max(range(8),key=lambda k:(m[k],old[k])),'tie')
            src=ho[:,greedy];dst=ho[:,win]
            d=dict(n=len(src),ties=int(len(top)>1),different=int(greedy!=win),old=int((src>0).sum()),new=int((dst>0).sum()),
                gained=int(((src==0)&(dst>0)).sum()),lost=int(((src>0)&(dst==0)).sum()),old_return=float(src.sum()),new_return=float(dst.sum()))
            rows.append(dict(fold=i,old_action=greedy,chosen=win,top=top.tolist(),**d))
            counts[case['kind']].update(d);counts['both'].update(d)
        gains[case['id']]=dict(parent=case['parent'],kind=case['kind'],rows=rows)
    require(len(gains)==len(items),'unique state')
    gate=lambda v:v['new']>v['old'] and v['new_return']>v['old_return']
    return dict(groups=counts,details=gains,combined=gate(counts['both']),native_only=gate(counts['native']),
        no_native_loss=counts['native']['lost']<=counts['native']['gained'] and counts['native']['new_return']>=counts['native']['old_return'])
if __name__=='__main__':
    root=X/'checks/roads-gates/decision'/digest(X/'roads112.py')[:10]
    v=read(root/'verified.json')
    require(v['tape']==digest(root/'tapes.z') and v['result']==digest(root/'result.json'),'receipt')
    proof=split_choices(json.loads(zlib.decompress((root/'tapes.z').read_bytes())))
    ref=read(root/'result.json')
    require(proof['combined']==ref['gate'],'gate')
    for k,s in ref['by_kind'].items():
        a=proof['groups'][k]
        require((s['old_wins'],s['selected_wins'],s['old_returns'],s['selected_returns'])==(a['old'],a['new'],a['old_return'],a['new_return']),'rates')
    f=X/'checks'/('choices-'+digest(Path(__file__))[:10]+'.json')
    save(f,dict(source=v,**proof))
    print(name(f),proof['groups'])
