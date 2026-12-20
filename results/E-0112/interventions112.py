"""H-04/H-16/M-38. Read the stored releases once and recompute paired changes at map level."""
from scope112 import *
import cutlist112
import latetotals112 as a
from collections import Counter
from functools import lru_cache
ENTRY=Path(__file__)
BASE=X/'checks/label-effects'/digest(ENTRY)[:10]
SOURCE=a.seq.SOURCES
ORDER=a.seq.STAGES
def source(key):
    p=a.BASE/(key+'.json');z=read(p)
    require(z['code']==digest(a.ENTRY)and z['protocol']==key and set(z['stages'])==set(SOURCE if key=='fixed'else ORDER),'ledger')
    return z
@lru_cache(maxsize=256)
def stack(key,k):
    t=source(key)['stages'][k];home,rides,cert=a.locate(key,k)
    require(sha(pack(rides))==t['dev'] and t['points'][-1]['receipt']==cert,'release')
    links=t['points']
    for r in links:require(digest(D/r['locus'])==r['sha'],'contract')
    tasks={b['name']:b for b in rides}
    require(len(rides)==len(tasks)==100 and t['wins']==sum(x['success']for x in rides)
            and t['moves']==sum(len(x['commands']) for x in rides),'metric')
    return t,tasks
def diff(x,y,k):
    v,l=stack(x,k);w,r=stack(y,k)
    require(l.keys()==r.keys(),'panel keys')
    rec={}
    for n in sorted(l):
        s,t=l[n],r[n];p,q=s['commands'],t['commands']
        require(s['geometry']==t['geometry'],'dev geometry')
        pos=next((i+1 for i,(u,f)in enumerate(zip(p,q))if u!=f),min(len(p),len(q))+1 if len(p)!=len(q)else None)
        if pos is None:require(all(s[key]==t[key]for key in ('success','status','actual_return','steps','services')),'same commands')
        rec[n]=[s['success'],t['success'],pos]
    identical=sum(d[2] is None for d in rec.values())
    counts=Counter((d[0],d[1])for d in rec.values())
    changed=lambda pair:[n for n,(b,c,i)in rec.items()if (b,c)==pair]
    line=dict(left=v['wins'],right=w['wins'],same=identical,common=counts[1,1],
              gained=changed((0,1)),lost=changed((1,0)),first=sum(s[2]==1 for s in rec.values()),
              detours=[u['by_class'].get('detour/success',0)for u in (v,w)],commands=[u['moves']for u in (v,w)],
              updates=[u['cost']['updates']for u in (v,w)],rows=[u['cost'].get('draws')for u in (v,w)],
              nonzero=[u['gradient']['nonzero']for u in (v,w)],order=v['ordering']==w['ordering'],parent=v['parent']==w['parent'])
    require(len(line['gained'])-len(line['lost'])==w['wins']-v['wins'],'net')
    if y=='own':
        check(line,v['delta'])
    return line
def check(q,d):
    require(q['same']==d['identical'] and q['common']==d['common'] and all(q[t]==sorted(d[t]) for t in ('gained','lost')),'independent comparison')
def signed(tag,inputs,extra):
    ps=[ENTRY,a.ENTRY,Path(cutlist112.__file__),*[a.BASE/(key+'.json')for key in inputs],*extra]
    return dict(control=tag,inputs={name(p):digest(p) for p in ps})
def base():
    records={};files=[]
    for k in SOURCE:
        row=diff('fixed','own',k)
        require(row['parent'] and row['updates'][0]==row['updates'][1],'not a local control')
        p=a.j.RECHECK/k;doc=read(p/'verified.json')
        require(doc['paired']==digest(p/'pair.json') and doc['registration']==digest(p/'registration.json'),'pair')
        check(row,read(p/'pair.json')['fixed_to_own'])
        files+=[p/'verified.json',p/'pair.json']
        effect=doc['details'].get('stats',doc['details'])
        if k in ('L38','D43','W44'):
            for z in ('lost','added'):effect[z]=len(effect[z])
        records[k]=dict(row,effect=effect)
    combined={};control=a.m.OLD/'comparison.json'
    for k in ORDER:
        v=diff('held','own',k);pair=a.m.OLD/k/'delta.json'
        require(digest(pair)==read(control)['stages'][k]['paired'],'stages')
        check(v,read(pair));combined[k]=v
        files.append(pair)
    d=signed('local source and nominal threshold',['own','fixed','held'],files+[control])
    d.update(single=records,nominal=combined,order=SOURCE,stages=ORDER)
    print(name(BASE),save(BASE/'immediate.json',d))
    for k,z in records.items():print(k,z['left'],z['right'],len(z['gained']),len(z['lost']),z['same'],z['first'])
def matched():
    receipt=a.seq.BASE/'verified.json';effects=a.seq.BASE/'effects.json'
    r=read(receipt);require(r['comparisons']==digest(effects),'effects')
    table=read(effects);local=read(BASE/'immediate.json')
    for f,h in local['inputs'].items():require(digest(D/f)==h,'file changed '+f)
    out=signed('ordered label changes, common GRPO IDs and update counts',['own','held',*map(str,range(10))],
        [BASE/'immediate.json',receipt,effects])
    summary=[];maps={};changes={}
    for i,trial in enumerate(r['trials']):
        label=str(i);v,tasks=stack(label,'M1')
        require(i==trial['index'] and v['points'][-1]['receipt']['weights']==trial['weights'] and
                v['wins']==trial['wins'] and v['dev']==trial['sha256'],'terminal')
        for n,t in tasks.items():maps.setdefault(n,[]).append(t['success'])
        tab=source(label);cost=tab['totals'];bench=source('own')
        require(all(tab['stages'][k]['ordering']==bench['stages'][k]['ordering'] and
                     tab['stages'][k]['cost']['updates']==bench['stages'][k]['cost']['updates'] for k in ORDER),'work')
        summary.append(dict(n=i,live=SOURCE[:i],held=SOURCE[i:],wins=v['wins'],budget=cost,by_class=v['by_class'],moves=v['moves']))
        if not i:continue
        k=SOURCE[i-1];single=diff(str(i-1),label,k)
        require(single['parent'] and single['updates'][0]==single['updates'][1],'source isolation')
        check(single,table[k][k]['change'])
        require(all(local['single'][k][col]==val for col,val in single.items()),'local control')
        for phase in table[k]:
            detail=diff(str(i-1),label,phase);check(detail,table[k][phase]['change'])
        changes[k]=dict(single=single,end=detail if phase=='M1'else diff(str(i-1),label,'M1'))
    require(len(summary)==10 and all(len(row)==10 for row in maps.values()),'arms')
    flip=Counter(sum(x!=y for x,y in zip(row,row[1:])) for row in maps.values())
    endpoint=diff('0','9','M1')
    require(sum(v['end']['right']-v['end']['left']for v in changes.values())==endpoint['right']-endpoint['left'],'telescoping')
    require(sum(m*count for m,count in flip.items())==sum(len(v['end']['lost'])+len(v['end']['gained']) for v in changes.values()),'switches')
    out.update(summary=summary,changes=changes,endpoint=endpoint,order=SOURCE,paths=maps,changes_per_map=flip,
            budget_effect=diff('held','0','M1'),all_stages={k:diff('0','9',k)for k in ORDER})
    print(name(BASE),save(BASE/'matched.json',out),flip)
if __name__=='__main__':
    {'base':base,'matched':matched}[sys.argv[1]]()
