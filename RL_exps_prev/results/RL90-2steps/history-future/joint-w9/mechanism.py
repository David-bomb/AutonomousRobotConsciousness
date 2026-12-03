"""Descriptive audit of which prediction components changed decisions and physical outcomes."""
import json
from collections import Counter
from banks import P,write
from analysis_joint import actual,accepted
def describe(rows):
    support=Counter();effects={};vote=Counter();phase=Counter();bands={}
    def tally(ds,k,r):
        ds.setdefault(k,Counter()).update(cases=1,gain=int(actual(r)>0),loss=int(actual(r)<0),unchanged=int(actual(r)==0))
    for r in rows:
        z=r['prediction'];k=len(z['strict']);support[str(k)]+=1;scores=z['scores']['4'];strict=scores['strict']
        cls='no witness' if not k else 'H24 selects alternative' if strict[2]>=.5 else 'H24 selects W9' if strict[2]<=-.5 else 'static fallback'
        tally(bands,cls,r)
        for m in ('strict-H1','old','strict-both-H24','raw-H24'):
            h=accepted(r,'joint-H24',4);b=accepted(r,m,4)
            if h!=b:tally(effects,m+(' to alternate' if h else ' to W9'),r)
        if not k:continue
        ss=[];rr=[]
        for wid in z['strict']:
            w=z['worlds'][wid];vs=[]
            for ph in w['phases']:
                tr=w['traces'][ph];vs.append(tr['alternative']['tail'][2]-tr['own']['tail'][2])
            ss.append(sum(vs)/len(vs))
            phase['opposed admissible phases']+=min(vs)<0<max(vs);phase['two admissible phases']+=len(vs)==2
        for wid in z['raw'][:k]:
            w=z['worlds'][wid];vs=[tr['alternative']['tail'][2]-tr['own']['tail'][2] for tr in w['traces']];rr.append(sum(vs)/len(vs))
        vote.update(supported=1,disagreement_among_strict_worlds=int(len(set(ss))>1),opposed_strict_worlds=int(min(ss)<0<max(ss)),
                    raw_and_strict_different_means_same_width=int(sum(ss)/len(ss)!=sum(rr)/len(rr)),
                    raw_and_strict_opposite_means_same_width=int(sum(ss)*sum(rr)<0))
    return dict(rows=len(rows),strict_world_counts=support,decision_bands=bands,discordant_decision_outcomes=effects,votes=vote,phases=phase)
def main():
    d={}
    for name in ('historical','supplement','new-scores'):
        rows=[json.loads(p.read_bytes()) for p in sorted((P/name).glob('*.json'))];d[name]=describe(rows)
        if name=='new-scores':
            for label,flag in [('new-first-1000',True),('new-last-1000',False)]:d[label]=describe([r for r in rows if (r['batch']<10)==flag])
    write(P/'mechanism.json',d)
if __name__=='__main__':main()
