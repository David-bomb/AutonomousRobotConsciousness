"""Independent seeds and immutable training-source exclusions; other banks contribute geometry hashes only."""
import hashlib,importlib.util,json,os,re,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;LAB=Path(os.environ.get('LAB_ROOT','C:/Users/David/pers_projects/Codex_research_lab'));DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));SUITE=DIP/'results/RL90-2steps';PARENT=SUITE/'directions/family-fuel';SEEDS={'pick':891134903,'first':891134901,'second':891134902}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):p.write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def main():
    known=set((PARENT/'exclusions.txt').read_text().split());pattern=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"');ledger={}
    def add(p):
        g={z.group(1).decode() for z in pattern.finditer(p.read_bytes())};ledger[str(p)]=len(g);known.update(g)
    for p in (LAB/'projects').rglob('*.jsonl'):
        if p.is_relative_to(HERE) or 'work' in p.parts:continue
        if p.name in {'block-1.jsonl','block-2.jsonl','hold-1.jsonl','hold-2.jsonl','pick.jsonl'} or p.name.endswith(('-maps.jsonl','-train.jsonl')):add(p)
    add(DIP/'results/E-0016/sequence/spatial/large.jsonl');b=set(known);(HERE/'excluded.txt').write_text('\n'.join(sorted(b))+'\n',encoding='ascii');src=DIP/'results/ARC-dot/source/ARC-stress-100/make_hard_maps.py';sp=importlib.util.spec_from_file_location('_mandatory_generator',src);g=importlib.util.module_from_spec(sp);sys.modules[sp.name]=g;sp.loader.exec_module(g);sets={}
    for bank,seed in SEEDS.items():
        g.SEED=seed;rr=list(g.generate(known));ids={r['geometry'] for r in rr};assert len(rr)==len(ids)==100 and not ids&known;known.update(ids)
        for r in rr:r['name']=f'mandatory-{seed}-{r["name"]}'
        path=HERE/(bank+'-maps.jsonl');path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rr),encoding='utf8',newline='\n');sets[bank]=dict(seed=seed,sha256=digest(path),n=len(ids),tiers=dict(Counter(r['tier'] for r in rr)),overlap=0)
    save(HERE/'registration.json',dict(parent=digest(PARENT/'freeze.json'),parent_seal=digest(PARENT/'seal.json'),operator={p:digest(HERE/p) for p in ('first_refuel.py','fuel_gate.py')},excluded=len(b),excluded_sha=digest(HERE/'excluded.txt'),banks=sets,sources=ledger,arms=['wave9','previous strict family','public-proof','ordinary frozen mixture','family frozen mixture'],presets={'balanced':[.60,.36],'medium':[.75,.40],'certain':[.90,.35],'strict':[.97,.22]},select='One common threshold. Maximize sum of paired binary finish gains of both learned arms, then minimum of arm gains, then fewer losses, then fewer altered trips. Final tie follows preset order.',positive='Positive net finish gain against wave9 in aggregate and non-negative gain in each prospective hundred. Also report direct family/ordinary comparison.'))
    print('registered',len(b),[(k,v['sha256']) for k,v in sets.items()],flush=True)
if __name__=='__main__':main()
