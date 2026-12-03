"""Register balanced new geometries using only previous fingerprints."""
import hashlib,importlib,json,re,sys
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent;LAB=P.parents[2];DIP=Path('C:/Users/David/University/Diplom')
PRIOR=LAB/'projects/diplom-rl90-capacity-filter/paired-history'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
    q=p.with_suffix('.partial');q.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8');q.replace(p)
def main():
    sys.path.insert(0,str(DIP));g=importlib.import_module('results.ARC-dot.source.ARC-stress-100.make_hard_maps')
    sources=[PRIOR/'excluded.txt',*(PRIOR/n for n in ('hold-1.jsonl','hold-2.jsonl','causal.jsonl'))]
    sources.extend(LAB/'projects/diplom-rl90-reverse-gauge/reverse-choice'/n for n in ('pick-maps.jsonl','hold-1-maps.jsonl','hold-2-maps.jsonl'))
    sources.extend(LAB/'projects/diplom-rl90-local-analogues/local-fuel'/f'bank-{j}.jsonl' for j in range(101,110))
    old=LAB/'projects/diplom-rl90-belief-rollout/closed-loop-worlds'
    sources.extend(old/n for n in ('excluded-before-cold.txt','first-geometry.txt','second-geometry.txt','pick-geometry.txt'))
    excluded=set();audit={};pattern=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"')
    for f in sources:
        data=f.read_bytes();ids=set(data.decode().split()) if f.suffix=='.txt' else {x.decode() for x in pattern.findall(data)}
        assert ids and all(len(x)==64 for x in ids);audit[f.relative_to(LAB).as_posix()]=dict(sha256=sha(f),count=len(ids),added=len(ids-excluded));excluded|=ids
    (P/'excluded.txt').write_text('\n'.join(sorted(excluded))+'\n',encoding='ascii');initial=len(excluded)
    folder=P/'banks';folder.mkdir(exist_ok=True);banks={}
    seeds=[('first',893350101),('second',893350102),('pick',893350103)]+[(f'train-{j:02}',893350201+j) for j in range(20)]
    for name,seed in seeds:
        g.SEED=seed;rows=list(g.generate(excluded));ids={r['geometry'] for r in rows}
        assert len(ids)==len(rows)==100 and not ids&excluded;excluded|=ids
        for r in rows:r['name']=f'joint-{seed}-'+r['name']
        out=b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for r in rows);dest=folder/(name+'.jsonl')
        if dest.exists():assert dest.read_bytes()==out
        else:dest.write_bytes(out)
        banks[name]=dict(seed=seed,sha256=sha(dest),tier=dict(Counter(r['tier'] for r in rows)))
    write(P/'banks.json',dict(excluded=initial,exclusion_sha=sha(P/'excluded.txt'),sources=audit,banks=banks,generated=len(excluded)-initial,generator_sha=sha(Path(g.__file__)),plan_sha=sha(P/'protocol.json')))
    print('registered',initial,'previous and',len(excluded)-initial,'fresh geometries',flush=True)
if __name__=='__main__':main()
