"""Combine fixed candidate results on identical complete starts and keep all negative outcomes."""
import argparse,json
from banks import HERE,save
from trials import summary

def compare(prefixes):
    entries={};indexed={}
    for p in prefixes:
        path=HERE/(p+'.jsonl');rows=list(map(json.loads,path.read_bytes().splitlines()))
        save(HERE/(p+'.summary.json'),summary(rows))
        for r in rows:
            key=r['geometry'];assert r['step']==0
            for n,run in r['runs'].items():
                old=entries.setdefault(n,{}).setdefault(key,run);assert old['actions']==run['actions'] and old['outcome']==run['outcome'],(n,key)
            indexed[key]=r['index']
    table={}
    for name,rr in entries.items():
        parent=entries['parent'];counts=dict(n=0,success=0,parent_success=0,rescued=0,lost=0,edited=0,once=0,changes=0);w=[];l=[]
        for key,run in rr.items():
            p=parent[key]['outcome']=='SUCCESS';win=run['outcome']=='SUCCESS';counts['n']+=1;counts['success']+=win;counts['parent_success']+=p
            counts['rescued']+=win and not p;counts['lost']+=p and not win;counts['edited']+=bool(run['edits']);counts['changes']+=len(run['edits']);counts['once']+=len(run['edits'])==1
            if win and not p:w.append(indexed[key])
            if p and not win:l.append(indexed[key])
        counts.update(wins=w,losses=l,objective=counts['rescued']-1.7*counts['lost']);table[name]=counts
    return table

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('inputs',nargs='+');a=p.parse_args();res=compare(a.inputs);save(HERE/(a.name+'.json'),res)
    for n,v in sorted(res.items(),key=lambda a:(a[1]['n'],a[1]['objective']),reverse=True)[:14]:print(n,v['n'],v['rescued'],v['lost'],v['edited'],flush=True)
