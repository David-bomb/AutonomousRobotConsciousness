"""Audit training-bank identities and conservative published ancestry using geometry digests only."""
from collections import Counter
from hashlib import sha256
from hard_banks import HERE,CONTACT,FRESH,DELAY,KEY,put,sha,panel
import gzip,json
def ids(f):
    with f.open('rb') as stream:return {m[1].decode() for l in stream if (m:=KEY.search(l))}
def digest(x):return sha256('\n'.join(sorted(x)).encode()).hexdigest()
def main():
    parents=json.loads((CONTACT/'seal.json').read_bytes());source={};ancestor=set()
    for p,h in parents['extra_train'].items():
        f=(CONTACT/p).resolve();assert sha(f)==h;s=ids(f);assert s
        ancestor|=s;source[p]=dict(count=len(s),sha256=h,geometry_sha256=digest(s))
    groups={};seen=set()
    for s in ('train','valid'):
        ds=set();files={}
        for f in sorted(FRESH.glob(s+'-*.jsonl')):
            v=ids(f);assert len(v)==100 and not seen&v;ds|=v;seen|=v
            files[f.name]=dict(count=100,geometry_sha256=digest(v),sha256=sha(f))
        assert len(ds)==(16000 if s=='train' else 800);groups[s]=ds
        put(HERE/(s+'-source-manifest.json'),files)
    prior=set((DELAY/'excluded.txt').read_text().splitlines())
    exclusions=set(gzip.open(HERE/'exclusions.txt.gz','rt',encoding='ascii').read().splitlines())
    assert groups['train']|groups['valid']<=exclusions
    for s in ('pick','hold-1','hold-2'):
        choices=panel(s);v={r['geometry'] for r in choices};assert len(v)==100 and not v&(seen|exclusions);groups[s]=v;seen|=v
    table={k:dict(count=len(v),geometry_sha256=digest(v),intersection_explicit_parent_sources=len(v&ancestor),intersection_prior_exclusion=len(v&prior),
                 overlap_other_new_banks={j:len(v&d) for j,d in groups.items() if k!=j}) for k,v in groups.items()}
    assert all(not x['intersection_explicit_parent_sources'] and not x['intersection_prior_exclusion'] for x in table.values())
    put(HERE/'lineage.json',dict(groups=table,parent_geometry_sources=source,parent_seal=sha(CONTACT/'seal.json'),known_exclusion=len(exclusions),
        scope='Exact geometry fingerprints and explicit stock-policy training manifests. The parent closure is conservative and may list components that the deployed scoring path never invokes. Unrecorded historical generator draws cannot be excluded by identity.'))
if __name__=='__main__':main()
