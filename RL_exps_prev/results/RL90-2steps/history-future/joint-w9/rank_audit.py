"""Paired bootstrap on entire geometries for the prespecified H1/H24 ranking diagnostics."""
import json
from collections import defaultdict
import numpy as np
from banks import P,write
from analysis_joint import actual
def audit(rows):
    groups=defaultdict(list)
    for r in rows:
        y=actual(r)
        if y:
            s=r['prediction']['scores']['4']
            groups[r['geometry']].append((y,s['strict'][0],s['strict'][2],s['raw'][2],s['strict-both'][2]))
    keys=sorted(groups);data=np.array([z for k in keys for z in groups[k]])
    if not len(data) or len(set(data[:,0]))<2:return dict(decisive_geometries=len(keys),contrasts={})
    gi=np.array([i for i,k in enumerate(keys) for _ in groups[k]]);pos=data[:,0]>0;neg=data[:,0]<0
    rng=np.random.default_rng(893350230);W=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=3000)
    ww=W[:,gi[pos],None]*W[:,None,gi[neg]];den=ww.sum((1,2));valid=den>0;comparisons=[];parts={}
    for name,col in [('strict-H1',1),('joint-H24',2),('raw-H24',3),('strict-both-H24',4)]:
        a=data[pos,col,None]-data[neg,col][None,:];v=(a>0)+.5*(a==0)
        estimates=(ww[valid]*v).sum((1,2))/den[valid];comparisons.append(estimates)
        parts[name]=dict(auc=float(v.mean()),cluster_percentile95=np.quantile(estimates,[.025,.975]).tolist())
    pair=parts['joint-H24']['auc']-parts['strict-H1']['auc'];delta=np.quantile(comparisons[1]-comparisons[0],[.025,.975]).tolist()
    return dict(decisive_geometries=len(keys),rescues=int(pos.sum()),losses=int(neg.sum()),valid_bootstrap=int(valid.sum()),contrasts=parts,
                H24_minus_H1=dict(auc=pair,cluster_percentile95=delta))
def main():
    out={}
    for folder in ('historical','supplement','new-scores'):
        rows=[json.loads(f.read_bytes()) for f in sorted((P/folder).glob('*.json'))];out[folder]=audit(rows)
        out[folder+'-supported-only']=audit([r for r in rows if r['prediction']['supported']])
        if folder=='new-scores':
            out['new-first-1000']=audit([r for r in rows if r['batch']<10]);out['new-last-1000']=audit([r for r in rows if r['batch']>=10])
    write(P/'rank-uncertainty.json',out)
if __name__=='__main__':main()
