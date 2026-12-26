"""Register prospective functional tests and produce entirely new training geometries."""
import argparse,hashlib,importlib.util,json,os,re,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;LAB=Path(os.environ.get('LAB_ROOT','C:/Users/David/pers_projects/Codex_research_lab'));DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));SUITE=DIP/'results/RL90-2steps';SOURCE=DIP/'results/E-0016/sequence/spatial/large.jsonl';FAM=SUITE/'directions/family-fuel';MAND=SUITE/'directions/family-mandatory-test';GEN=DIP/'results/ARC-dot/source/ARC-stress-100/make_hard_maps.py';SEEDS={'pick':891137103,'first':891137101,'second':891137102,'development-a':891137104,'development-b':891137105}
DELAYS=(0,1,2,4,6,8,12,16,24,32,48)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def generator():
    sp=importlib.util.spec_from_file_location('_reserve_mapgen',GEN);g=importlib.util.module_from_spec(sp);sys.modules[sp.name]=g;sp.loader.exec_module(g);return g
def put(p,rr):p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rr),encoding='utf8',newline='\n')
def make(g,seed,ex):
    g.SEED=seed;rr=list(g.generate(ex));ids={r['geometry'] for r in rr};assert len(rr)==len(ids)==100 and not ids&ex;ex.update(ids)
    for r in rr:r['name']=f'delay-{seed}-{r["name"]}'
    return rr
def register():
    ex=set((MAND/'excluded.txt').read_text().split());pat=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"');sources={}
    for p in (LAB/'projects').rglob('*.jsonl'):
        if p.is_relative_to(HERE) or 'work' in p.parts:continue
        if p.name in {'block-1.jsonl','block-2.jsonl','hold-1.jsonl','hold-2.jsonl','pick.jsonl'} or p.name.endswith(('-maps.jsonl','-train.jsonl')):
            ids={m.group(1).decode() for m in pat.finditer(p.read_bytes())};ex.update(ids);sources[str(p.relative_to(LAB))]=len(ids)
    ex.update(r['geometry'] for r in lines(SOURCE));p=HERE/'excluded.txt';p.write_text('\n'.join(sorted(ex))+'\n',encoding='ascii');g=generator();out={}
    for bank,seed in SEEDS.items():
        rr=make(g,seed,ex);dest=HERE/(bank+'-maps.jsonl');put(dest,rr);out[bank]=dict(seed=seed,sha=digest(dest),tiers=dict(Counter(r['tier'] for r in rr)))
    save(HERE/'registration.json',dict(banks=out,excluded=len(p.read_text().split()),exclusion_sha=digest(p),sources=sources,existing_source=digest(SOURCE),generator=digest(GEN),fresh_train_seeds=[891138000,891138159],fresh_validation_seeds=[891138170,891138177],delays=DELAYS,objective='Binary possibility of completing the physical level after k useless resource-consuming ticks at this location, then the specified action. No service during delay. All target shifts independent.',match='Identical physical states, architecture, optimizer, initialization, example order and updates. The single-target head repeats the k0 label on all outputs. Both use ordinary input and previous F/R only.',selection='Training and development may construct gates. Pick 891137103 selects/finalizes both configurations before either fresh hundred. Report every map-paired gain/loss; positive transfer requires net positive in total without a negative individual hundred.'))
    print('prospective banks',out,flush=True)
def fresh():
    ex=set((HERE/'excluded.txt').read_text().split());g=generator()
    for bank in SEEDS:ex.update(r['geometry'] for r in lines(HERE/(bank+'-maps.jsonl')))
    dst=HERE/'fresh';dst.mkdir(exist_ok=True);stats={}
    for prefix,seeds in [('train',range(891138000,891138160)),('valid',range(891138170,891138178))]:
        for j,seed in enumerate(seeds):
            p=dst/f'{prefix}-{j:03}.jsonl'
            if p.exists():rr=lines(p);ids={r['geometry'] for r in rr};assert not ids&ex;ex.update(ids)
            else:rr=make(g,seed,ex);tmp=p.with_suffix('.partial');put(tmp,rr);tmp.replace(p)
            stats[p.name]=digest(p)
            if j%10==0:print(prefix,j,len(ex),flush=True)
    save(HERE/'fresh-manifest.json',dict(files=stats,train=16000,valid=800,mutually_distinct=True,isolated_from_reserved=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','fresh']);arg=p.parse_args();(register if arg.stage=='register' else fresh)()
