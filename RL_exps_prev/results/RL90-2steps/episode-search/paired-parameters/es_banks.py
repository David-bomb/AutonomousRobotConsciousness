"""Register spatial training panels and check held geometry without reading earlier outcomes."""
from hashlib import sha256
from pathlib import Path
import gzip,json,os,random,sys
HERE=Path(__file__).resolve().parent
LAB=next((p for p in HERE.parents if (p/'orchestrator/workflow.py').is_file()),Path(os.getenv('RESEARCH_LAB','C:/Users/David/pers_projects/Codex_research_lab')))
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
RUN=DIP/'results/RL90-2steps'; REV=RUN/'reverse-gauge/reverse-choice'; DEST=RUN/'episode-search/paired-parameters'
OLD=LAB/'projects/diplom-rl90';sys.path[:0]=[str(REV),str(DIP)]
from rev_banks import FRESH,GEN,KEY,put,sha,rows
def fingerprints(path):
    if path.suffix=='.txt':return set(path.read_text(encoding='ascii').splitlines())
    with path.open('rb') as f:return {m[1].decode() for line in f if (m:=KEY.search(line))}
def locate(name):
    direct=OLD/name
    if direct.is_file():return direct
    first,rest=name.split('/',1)
    return LAB/'projects'/('diplom-rl90-'+first)/rest
def panel(s):return rows(HERE/(s+'-maps.jsonl'))
def dumpmaps(p,rr):
    payload=b''.join((json.dumps(r,separators=(',',':'))+'\n').encode('ascii') for r in rr)
    if p.exists() and p.stat().st_size:assert p.read_bytes()==payload
    else:p.write_bytes(payload)
def training():
    pool={t:[] for t in ['H1','H2','H3','H4']};rng=random.Random(893353104)
    for j in range(110,144):
        for r in rows(FRESH/f'train-{j:03}.jsonl'):pool[r['tier']].append(r)
    for rr in pool.values():rng.shuffle(rr)
    for k,name in enumerate(['pilot']+[f'round-{i}' for i in range(1,8)]):
        rr=[r for tier in pool for r in pool[tier][6*k:6*k+6]];rng.shuffle(rr);dumpmaps(HERE/(name+'-maps.jsonl'),rr)
def main():
    training();receipt=OLD/'extra-map-separation-necessary-order.json';late=OLD/'late-map-separation.json'
    recent=json.loads(receipt.read_bytes());prior=json.loads(late.read_bytes());assert sha(late)==recent['previous_receipt']
    initial=locate('belief-rollout/closed-loop-worlds/excluded-before-cold.txt');assert sha(initial)==prior['earlier_sha256'];known=fingerprints(initial)
    for record in [prior,recent]:
        for name,spec in record['blocks'].items():
            p=locate(name);keys=fingerprints(p)
            assert sha(p)==spec['sha256'] and len(keys)==spec['unique'] and not (keys&known),name
            known.update(keys)
        assert len(known)==(recent['previous_unique'] if record is prior else recent['total_unique'])
    extra={}
    candidates=set()
    for pattern in ['*-maps.jsonl','hold-*.jsonl','pick.jsonl','first.jsonl','second.jsonl','causal.jsonl','block-*.jsonl']:
        candidates.update((LAB/'projects').glob('diplom-rl90-*/*/'+pattern))
    for pattern in ['*-hold/block-*.jsonl','development-*/block-*.jsonl','transfer-banks-*/block-*.jsonl']:
        candidates.update(OLD.glob(pattern))
    candidates.update(FRESH.glob('*.jsonl'))
    for p in sorted(candidates):
        if p.parent==HERE:continue
        ids=fingerprints(p);known.update(ids);extra[str(p)]=[len(ids),sha(p)]
    with gzip.open(HERE/'excluded.txt.gz','wt',encoding='ascii') as f:f.write('\n'.join(sorted(known))+'\n')
    used=set();banks={}
    for split,seed in [('pick',893353103),('hold-1',893353101),('hold-2',893353102)]:
        p=HERE/(split+'-maps.jsonl');GEN.SEED=seed
        if not p.exists() or not p.stat().st_size:
            rr=list(GEN.generate(known|used))
            for r in rr:r['name']=f'episode-search-{seed}-'+r['name']
            dumpmaps(p,rr)
        rr=rows(p);ids={r['geometry'] for r in rr}
        assert len(ids)==len(rr)==100 and not ids&(known|used)
        assert all(sum(r['tier']==t for r in rr)==25 for t in ['H1','H2','H3','H4']) and all(GEN.geometry(r['grid'])==r['geometry'] for r in rr)
        used.update(ids);banks[split]=dict(seed=seed,sha256=sha(p),geometry_sha256=sha256('\n'.join(sorted(ids)).encode()).hexdigest())
    put(HERE/'banks.json',dict(registration=sha(HERE/'registration.md'),global_receipt=sha(receipt),global_count=recent['total_unique'],excluded=len(known),extra=extra,banks=banks,training={s:sha(HERE/(s+'-maps.jsonl')) for s in ['pilot']+[f'round-{i}' for i in range(1,8)]}))
def replay():
    record=json.loads((HERE/'banks.json').read_bytes());known=set(gzip.open(HERE/'excluded.txt.gz','rt').read().splitlines());used=set()
    assert len(known)==record['excluded']
    for split in ['pick','hold-1','hold-2']:
        spec=record['banks'][split];seed=spec['seed'];GEN.SEED=seed;rr=panel(split)
        assert sha(HERE/(split+'-maps.jsonl'))==spec['sha256']
        for a,b in zip(GEN.generate(known|used),rr,strict=True):
            a['name']=f'episode-search-{seed}-'+a['name'];assert a==b
        used.update(r['geometry'] for r in rr)
    assert len(used)==300
    training();assert all(sha(HERE/(s+'-maps.jsonl'))==v for s,v in record['training'].items())
    print('300 generated and 192 sampled geometries reproduced against frozen inventory',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['replay']:replay()
    else:main()
