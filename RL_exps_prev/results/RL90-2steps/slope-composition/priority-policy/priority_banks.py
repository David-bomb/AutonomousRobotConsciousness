"""Build eight independent panels using only fingerprints from previously registered banks."""
from hashlib import sha256
from pathlib import Path
import gzip,json,os,re,sys
HERE=Path(__file__).resolve().parent
LAB=next((p for p in HERE.parents if (p/'orchestrator/workflow.py').is_file()),Path(os.getenv('RESEARCH_LAB','C:/Users/David/pers_projects/Codex_research_lab')))
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
OLD=LAB/'projects/diplom-rl90';RUN=DIP/'results/RL90-2steps';ES=RUN/'episode-search/paired-parameters';DEST=RUN/'slope-composition/priority-policy'
sys.path[:0]=[str(ES),str(DIP)]
from es_banks import GEN,KEY,rows,put,sha,dumpmaps
SEEDS={str(n):291152000+n for n in [201,202,301,302,311,312,313,314]}
def panel(split):
    if str(split)=='dev':return rows(DIP/'results/E-0016/data/dev.jsonl')
    return rows(HERE/f'bank-{split}.jsonl')
def ids(p):
    if p.suffix=='.gz':return set(gzip.decompress(p.read_bytes()).decode('ascii').splitlines())
    if p.suffix=='.txt':return set(p.read_text(encoding='ascii').splitlines())
    with p.open('rb') as f:return {m[1].decode() for line in f if (m:=KEY.search(line))}
def locate(name,checksum):
    if name=='excluded.txt.gz':candidates=[LAB/'projects/diplom-rl90-episode-search/paired-parameters'/name]
    else:
        pr=LAB/'projects';candidates=[OLD/name,*pr.glob('diplom-rl90-*/'+name),*pr.glob('diplom-rl90-*/*/'+name),*pr.glob('diplom-rl90-*/*/*/'+name)]
    matched=[p for p in candidates if p.is_file() and sha(p)==checksum];assert matched,(name,checksum)
    return matched[0]
def main():
    folder=OLD/'combined-credit-hold';receipt=folder/'concurrent-separation.json';record=json.loads(receipt.read_bytes());known=set();inventory={}
    for key,h in record['inputs'].items():
        p=locate(key,h);known.update(ids(p));inventory[str(p)]=h
    assert len(known)==record['previous']
    for p in sorted(folder.glob('block-*.jsonl')):
        digest=ids(p);assert len(digest)==100 and not digest&known;known.update(digest);inventory[str(p)]=sha(p)
    assert len(known)==record['total']
    extra=set();pr=LAB/'projects'
    for pat in ('*-maps.jsonl','bank-*.jsonl','hold-*.jsonl','pick.jsonl','first.jsonl','second.jsonl','geometry.txt'):
        extra.update(pr.glob('diplom-rl90-*/*/'+pat))
    for pat in ('*-hold/block-*.jsonl','transfer-banks-*/block-*.jsonl','development-*/block-*.jsonl'):extra.update(OLD.glob(pat))
    frontier=LAB/'projects/diplom-rl90-witness-pairs/pair-frontiers/geometry.txt'
    assert sha(frontier)=='0ee2dcffa983bfaed75aacb1d3fc99e6100e8dcfa3cd02d7ecc4d87e1ac3c6b9' and len(ids(frontier))==800
    extra.add(frontier);supp={}
    for p in sorted(extra):
        if p.parent==HERE:continue
        keys=ids(p);assert all(re.fullmatch('[0-9a-f]{64}',s) for s in keys),p
        known.update(keys);supp[str(p)]=[len(keys),sha(p)]
    frozen=HERE/'excluded.txt.gz'
    if frozen.exists():assert known==ids(frozen)
    else:frozen.write_bytes(gzip.compress(('\n'.join(sorted(known))+'\n').encode('ascii'),mtime=0))
    new=set();banks={}
    for split,seed in SEEDS.items():
        p=HERE/f'bank-{split}.jsonl';GEN.SEED=seed
        maps=list(GEN.generate(known|new))
        for r in maps:r['name']=f'priority-{seed}-'+r['name']
        dumpmaps(p,maps);keys={r['geometry'] for r in maps};assert len(keys)==len(maps)==100 and not keys&(known|new)
        assert all(GEN.geometry(r['grid'])==r['geometry'] for r in maps) and all(sum(r['tier']==t for r in maps)==25 for t in ['H1','H2','H3','H4'])
        new.update(keys);banks[split]=dict(seed=seed,file_sha256=sha(p),geometry_sha256=sha256('\n'.join(sorted(keys)).encode()).hexdigest())
    spatial=HERE/'geometry.txt';raw=('\n'.join(sorted(new))+'\n').encode('ascii')
    if spatial.exists():assert spatial.read_bytes()==raw
    else:spatial.write_bytes(raw)
    put(HERE/'banks.json',dict(registration=sha(HERE/'registration.md'),original_geometry_receipt=sha(receipt),receipt_before=record['previous'],receipt_after=record['total'],known=len(known),prior=inventory,additional=supp,banks=banks,own_union=len(new),own_geometry_sha256=sha(spatial),foreign_frontier_overlap=len(ids(frontier)&new)))
    print(len(known),len(new),sha(spatial),flush=True)
if __name__=='__main__':main()
