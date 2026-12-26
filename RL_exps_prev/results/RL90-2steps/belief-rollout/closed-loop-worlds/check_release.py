"""Verify that every ordinary-runtime optimization preserves the precomputed action-value comparison."""
import hashlib,json
import numpy as np
from core import HERE,save,unpack
from ordinary import proposal,value
import analysis as A
def check():
    cases=A.read('public.json');chosen=sorted(cases,key=lambda c:hashlib.sha256(('release-parity'+c['id']).encode()).digest())[:32]
    out=[]
    for c in chosen:
        v,h=unpack(c['obs']);record=A.read('predictions/'+c['id']+'.json');baseline,alt,ww=proposal(v,h)
        assert (baseline,alt)==(c['own'],c['alternative'])
        assert [hashlib.sha256(w).hexdigest() for w,_ in ww]==[w['geometry'] for w in record['worlds']]
        arms=np.array(A.features(record));row={}
        for horizon,k in ((1,0),(24,3)):
            a,x=value(v,h,horizon);assert a==alt and x==arms[1,k]-arms[0,k];row[horizon]=x
        out.append(dict(id=c['id'],own=baseline,alternative=alt,score=row))
    save(HERE/'release-parity.json',out);print('release parity',len(out),flush=True)
if __name__=='__main__':check()
