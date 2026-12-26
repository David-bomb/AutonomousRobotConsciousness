"""Reconcile named training releases only. This is separate from resumption and evaluation."""
import extraarchive112 as extra
from scope112 import *
import collections
ROOT=X/'checks/archive-union'/digest(Path(__file__))[:10]
def run(phase):
    require(phase.isalnum(),'phase')
    seals={}
    for folder in (A,extra.Z):
        seals[name(folder)]=read(folder/'seal.json')
        require(digest(folder/'manifest.json')==seals[name(folder)]['manifest'],'manifest')
    idx=read(A/'manifest.json')['files'];more=read(extra.Z/'manifest.json')
    require(not set(idx)&set(more['files']),'double name')
    by=collections.defaultdict(list)
    for k,i in idx.items():by[i['sha256']].append(k)
    total=idx|more['files']
    x=more['scope'];lst=extra.runs(extra.INDEX.read_text('utf-8-sig'))
    known={d:total[d+'/weights.pt']['sha256'] for d in lst}
    require(len(known)==4833 and sha(pack(known))==x['releases'],'not all releases bound')
    weights={p:r for p,r in more['files'].items()if p.endswith('.pt')and not p.endswith('state.pt')}
    other=set(weights)-set(x['signed'])
    old={p:by[weights[p]['sha256']]for p in other if weights[p]['sha256']in by}
    missing=sorted(other-set(old))
    require(len(weights)==463 and len(other)==82 and len(old)==80,'new policy counts')
    branches=x['missing'];deps={}
    for p in (e(105)/'audit-20261217/chain.json',F/'review-20261216/lineage.json',e(108)/'priorities.json',X/'dependencies.json',X/'resolved.json'):
        data=p.read_bytes()
        deps[name(p)]=dict(sha256=sha(data),names=sorted(a for a in branches if a.encode()in data))
    require(all(v['in_union']for v in x['parent_receipts'].values()),'absent parent')
    checks=[];altered=[]
    for p,rec in x['auxiliary_95'].items():
        f=D/p
        require(re.fullmatch(r'results/E-0095/runs/C95-\d{3}/s\d+-n\d+/state\.pt\.gz',p),'state scope')
        extra.legal(f)
        h=digest(f);checks.append([p,h])
        if h!=rec['sha256_training_receipt']:altered.append(p)
    out=dict(phase=phase,script=digest(Path(__file__)),seals=seals,files=len(total),online=len(known),
             online_unique=len(set(known.values())),new_releases=len(weights),matched_by_prior_receipt=len(weights)-len(other),
             same_as_first_seal=old,unattested_before_archive=missing,dependency_names=deps,additional_states_95=dict(
             validated_receipt_hash=len(checks)-len(altered),not_copied=len(checks),mismatch=altered,ordered=sha(pack(checks))),
             scopes='All E103 registered online nominations, released training buffers named in archive manifests. No statement about other historical rollback states.')
    save(ROOT/(phase+'.json'),out)
    print(name(ROOT),out['files'],out['online'],out['online_unique'],missing,out['additional_states_95']['validated_receipt_hash'],[v['names']for v in deps.values()])
    require(not altered and not any(v['names']for v in deps.values()),'inspect new findings')
if __name__=='__main__':run(sys.argv[1])
