"""Register fixed evaluation banks, reading only geometry IDs of other projects' map banks."""
import hashlib,importlib.util,json,os,re,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent;LAB=Path(os.environ.get('LAB_ROOT','C:/Users/David/pers_projects/Codex_research_lab'));DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
SUITE=DIP/'results/RL90-2steps';SOURCE=DIP/'results/E-0016/sequence/spatial/large.jsonl';SEEDS={'pick':891132703,'first':891132701,'second':891132702}
FAMILIES=('corridors','branching','loops','rooms')
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def generator():
    src=DIP/'results/ARC-dot/source/ARC-stress-100/make_hard_maps.py';s=importlib.util.spec_from_file_location('_family_generator',src);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m
def main():
    root=LAB/'projects';ledger={};seen=set();pattern=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"')
    for p in (root/'diplom-rl90-resource/excluded-before-budget.txt',root/'diplom-rl90/survey/twin-geometries-2400.txt'):
        ids=set(p.read_text().split());assert all(re.fullmatch('[0-9a-f]{64}',k) for k in ids);seen.update(ids);ledger[str(p.relative_to(LAB))]=len(ids)
    names={'block-1.jsonl','block-2.jsonl','hold-1.jsonl','hold-2.jsonl','pick.jsonl','hold-1-maps.jsonl','hold-2-maps.jsonl','pick-maps.jsonl','first-train.jsonl','second-train.jsonl','cal-train.jsonl','pick-train.jsonl'}
    for p in root.rglob('*.jsonl'):
        if p.is_relative_to(HERE) or p.name not in names or any(x in ('work','release','artifacts') for x in p.relative_to(root).parts):continue
        # Never parse rows from other studies: only extract their geometry fingerprint.
        ids={m.group(1).decode() for m in pattern.finditer(p.read_bytes())}
        if ids:seen.update(ids);ledger[str(p.relative_to(LAB))]=len(ids)
    assert any('contact-values' in k for k in ledger) and any('landmark-router-hold' in k for k in ledger)
    exclusions=HERE/'exclusions.txt';exclusions.write_text('\n'.join(sorted(seen))+'\n',encoding='ascii');g=generator();details={}
    for k,seed in SEEDS.items():
        g.SEED=seed;rows=list(g.generate(seen));ids={r['geometry'] for r in rows};assert len(rows)==len(ids)==100 and not ids&seen
        seen.update(ids)
        for r in rows:r['name']=f'fuel-{seed}-{r["name"]}'
        p=HERE/(k+'-maps.jsonl');p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows),encoding='utf8',newline='\n');details[k]=dict(seed=seed,sha256=digest(p),n=len(rows),tiers=dict(Counter(r['tier'] for r in rows)))
    save(HERE/'registration.json',dict(wave9=digest(SUITE/'wave9/seal.json'),exclusions=digest(exclusions),initial_excluded=len(exclusions.read_text().split()),sources=ledger,banks=details,
        train='Large ordinary layouts, real stock/consumption and physically replayed W9 paths. Training evaluation by geometry. Only pick may select policy thresholds. Freeze both models and gate before either fresh bank.',
        comparison='Identical architecture, initial tensors, pretraining reference, geometry split, examples, batches and update counts. Family labels enter only the privileged training loss. At deployment routing is predicted from the allowed ordinary input.',success='Report paired terminal changes on both fresh hundreds and direction errors on separately excluded training geometries.'))
    print('banks',len(ledger),len(exclusions.read_text().split()),details,flush=True)
if __name__=='__main__':main()
