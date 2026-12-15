import gzip,importlib,re
from collections import Counter
from base import *
def ids(p):
    data=p.read_bytes()
    if p.suffix=='.gz':return set(gzip.decompress(data).decode().splitlines())
    if p.suffix=='.txt':return set(data.decode().splitlines())
    return {k.decode() for k in re.findall(rb'"geometry"\s*:\s*"([0-9a-f]{64})"',data)}
def locate(name,h):
    projects=LAB/'projects'
    if name=='excluded.txt.gz':matches=[projects/'diplom-rl90-episode-search/paired-parameters/excluded.txt.gz']
    elif name.startswith('banks/'):matches=[projects/'diplom-rl90-history-future/joint-w9'/name]
    else:matches=[CORE/name,*(p/name for p in projects.glob('diplom-rl90-*'))]
    return next(p for p in matches if p.is_file() and sha(p)==h)
def main():
    public=CORE/'exit-frontier-hold';receipt=read(public/'concurrent-separation.json');union=set();src={}
    for n,h in receipt['inputs'].items():
        f=locate(n,h);got=ids(f);assert got;union.update(got);src[f.relative_to(LAB).as_posix()]=h
    assert len(union)==receipt['previous'];meta=read(public/'manifest.json')
    for n,rec in meta['banks'].items():
        f=public/n;assert sha(f)==rec['sha256'];got=ids(f);assert len(got)==100 and got.isdisjoint(union);union.update(got);src[f.relative_to(LAB).as_posix()]=sha(f)
    assert len(union)==receipt['total']==80176
    initial=len(union);(P/'excluded.txt').write_text('\n'.join(sorted(union))+'\n',encoding='ascii');sys.path.insert(0,str(DIP))
    gen=importlib.import_module('results.ARC-dot.source.ARC-stress-100.make_hard_maps');dest=P/'banks';dest.mkdir(exist_ok=True);registry={};mine=set()
    for suffix in (101,102,103,111,112,113,114):
        seed=893356000+suffix;gen.SEED=seed;r=list(gen.generate(union));new={z['geometry'] for z in r};assert len(new)==len(r)==100 and new.isdisjoint(union);union|=new;mine|=new
        for z in r:z['name']=f'exit-{seed}-'+z['name']
        f=dest/f'{seed}.jsonl';payload=b''.join((json.dumps(row,separators=(',',':'))+'\n').encode() for row in r)
        if f.exists():assert f.read_bytes()==payload
        else:f.write_bytes(payload)
        tier=Counter(z['tier'] for z in r);assert sorted(tier.values())==[25]*4
        registry[str(seed)]=dict(sha=sha(f),tier=tier)
    (P/'geometry.txt').write_text('\n'.join(sorted(mine))+'\n',encoding='ascii')
    write(P/'banks.json',dict(previous=initial,fresh=len(mine),sources=src,source_receipt=sha(public/'concurrent-separation.json'),banks=registry,geometry=sha(P/'geometry.txt'),plan=sha(P/'plan.json')))
    print(initial,len(mine),flush=True)
if __name__=='__main__':main()
