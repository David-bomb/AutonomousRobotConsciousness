"""Reserve cold maps by public geometry fingerprints without loading previous control mazes."""
import argparse,hashlib,importlib.util,json,re,sys
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent;LAB=P.parents[2];DIP=Path('C:/Users/David/University/Diplom')
PRE=LAB/'projects/diplom-rl90-time-reserve/delay-values'
GEN=DIP/'results/ARC-dot/source/ARC-stress-100/make_hard_maps.py'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def register():
    ex=set((PRE/'excluded.txt').read_text().split());extra={}
    pat=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"')
    files=list(PRE.glob('*-maps.jsonl'))+list((PRE/'fresh').glob('*.jsonl'))+list((PRE/'extra').glob('*.jsonl'))
    for p in files:
        ids={m.group(1).decode() for m in pat.finditer(p.read_bytes())};ex.update(ids);extra[p.relative_to(PRE).as_posix()]=len(ids)
    sp=importlib.util.spec_from_file_location('_imagined_mapgen',GEN);g=importlib.util.module_from_spec(sp);sys.modules[sp.name]=g;sp.loader.exec_module(g)
    banks={};total=len(ex)
    (P/'excluded-before-cold.txt').write_text('\n'.join(sorted(ex))+'\n',encoding='ascii')
    for name,seed in [('first',893344101),('second',893344102),('pick',893344103)]:
        g.SEED=seed;rows=list(g.generate(ex));ids={r['geometry'] for r in rows};assert len(rows)==len(ids)==100 and not ids&ex;ex.update(ids)
        for row in rows:row['name']=f'belief-{seed}-{row["name"]}'
        dst=P/(name+'-maps.jsonl');dst.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows),encoding='utf8',newline='\n')
        (P/(name+'-geometry.txt')).write_text('\n'.join(sorted(ids))+'\n',encoding='ascii')
        banks[name]=dict(sha256=digest(dst),seed=seed,tiers=dict(Counter(r['tier'] for r in rows)))
    (P/'cold-registration.json').write_text(json.dumps(dict(banks=banks,excluded=total,prior_hash=digest(PRE/'excluded.txt'),extra=extra,generator=digest(GEN)),indent=2))
    print('reserved',total,banks,flush=True)
if __name__=='__main__':register()
