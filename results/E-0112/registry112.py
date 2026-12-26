from scope112 import *
import collections
def assess():
    seal=read(A/'seal.json');require(digest(A/'manifest.json')==seal['manifest'],'manifest')
    index=read(A/'manifest.json')['files'];refs=collections.defaultdict(list)
    for f,r in index.items():
        if f.endswith(('.pt','.pt.gz','.safetensors','.pth')):refs[r['sha256']].append(f)
    d=read(X/'dependencies.json')
    out={};missing=[];parents={}
    for t,b in d['candidates'].items():
        plan=b['config'];c=plan['config'];p=plan['initial']
        reg=[]; selections=[]
        for f in (F/'runs'/t).glob('[0-9]*/config.json'):
            n=int(f.parent.name)
            if n>b['budget']:continue
            val=read(f);h=digest(f);require(h==index[name(f)]['sha256'],'configuration not archived')
            require(val['initial']==p and val['config']['budget']==n,'initial changed '+t)
            reg.append((n,h,val['config']))
            if 'selection_file' in val['config']:selections.append(val['config']['selection_file'])
        candidates=refs.get(p,[])
        actual=[f for f in candidates if not f.startswith('results/E-0103/baselines')]
        if c['origin']=='scratch':
            origin='RANDOM '+str(c['seed'])
        elif c['origin']=='distance24':
            origin='results/E-0103/runs/grpo-g4-grpo-s95002-family-fixed-r2/131072/weights.pt'
            require(origin in candidates,'distance24 parent')
        elif b['parents']:origin=','.join(b['parents'])
        elif actual:origin=min(actual,key=lambda k:(not k.startswith('results/E-0103/'),len(k)))
        else:
            origin='unresolved';missing.append(t)
        parents.setdefault(c['origin'],[]).append(origin)
        out[t]=dict(origin=origin,sha=p,possible_same_bytes=candidates,contracts=sorted(reg),early=b.get('W28') is not None,selection=selections,
                    cutoff=b['budget'],actual=b['commands'],groups=b['groups'],updates=b['updates'],prefix=b['prefix'],archived_state=b['state_available'])
    refs={k:sorted(set(v)) for k,v in parents.items()}
    for n,r in d['main'].items():require(index[r['path']]['sha256']==r['weight'],n)
    stats=dict(weights=sum(f.endswith('/weights.pt') for f in index),states=sum(f.endswith(('/state.pt','/state.pt.gz')) for f in index),
            generation_receipts=sum(f.endswith('/COMMIT') for f in index),originals=len(index),unresolved=missing,total_sources=len(out))
    print(stats)
    print(refs)
    print('root inventory',save(X/'resolved.json',dict(archive=seal,registrations=out,origins=refs,statistics=stats)))
if __name__=='__main__':assess()
