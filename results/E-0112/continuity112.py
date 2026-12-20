"""L-01. Cross-check transitive runtime sources against pre-training archives as well as local manifests."""
from scope112 import *
import sys
TARGET=X/'checks/module-closure'/digest(Path(__file__))[:10]
def archived():
    seal=read(A/'seal.json')
    require(digest(A/'manifest.json')==seal['manifest'],'manifest')
    source={p:v['sha256']for p,v in read(A/'manifest.json')['files'].items()if p.endswith('.py')}
    e0=read(X/'early/registration.json')['code']
    for p,h in e0.items():
        require(p not in source or source[p]==h,'archive vs earliest '+p)
        source[p]=h
    return source
def refs(path):
    v=read(path)
    sources={**v.get('code',{}),**v.get('source',{})}
    return {p:h for p,h in sources.items()if p.endswith('.py')}
def checked(code,fn=digest):
    bad={}
    for p,h in code.items():
        f=D/p
        require(f.suffix=='.py' and permitted(f),'non-source')
        if not f.is_file():bad[p]='missing'
        elif (v:=fn(f))!=h:bad[p]=v
    return bad
def collect(folder_names):
    files=archived()
    key_sources=['results/E-0094/policy_impl.py','results/E-0095/runtime.py','maze/environment.py','maze/memory.py']
    require(set(key_sources)<=files.keys(),'missing core')
    extras={}
    origins={}
    for d in ['early','head','ppo']+folder_names:
        f=X/d/'registration.json';m=refs(f)
        for k,v in m.items():
            require(files.get(k,v)==v,'inconsistent revision '+k)
            files[k]=v
        origins[d]=dict(file=digest(f),direct=len(m),implicit=[name for name in key_sources if name not in m])
    require(origins['head']['implicit'],'check scope')
    # Never edit a registered source. Model a mismatch only inside the comparison function.
    fixed=key_sources[:1]
    stale=lambda f:'0'*64 if name(f)in fixed else digest(f)
    require(not checked(refs(X/'head/registration.json'),stale),'changed direct premise')
    require(set(checked({k:files[k]for k in key_sources},stale))==set(fixed),'unobserved dependency')
    bad=checked(files)
    result=dict(files=files,origin=origins,tests=dict(unregistered=fixed,direct_rejected=False,closure_rejected=True),changed=bad)
    dest=TARGET/(sha(pack(origins))[:14]+'.json')
    save(dest,result)
    print(name(dest),len(files),'source mismatch',len(bad),list(bad)[:3])
    require(not bad,'resolve source drift')
if __name__=='__main__':collect(sys.argv[1:])
