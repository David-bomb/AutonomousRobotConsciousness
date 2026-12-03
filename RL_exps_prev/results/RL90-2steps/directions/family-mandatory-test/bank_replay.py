"""Regenerate all three registered maps files using the frozen exclusion snapshot."""
import importlib.util,json,sys
from register_test import HERE,DIP,SEEDS,lines,save,digest
def main():
    s=DIP/'results/ARC-dot/source/ARC-stress-100/make_hard_maps.py';sp=importlib.util.spec_from_file_location('_mandatory_bank_replay',s);g=importlib.util.module_from_spec(sp);sys.modules[sp.name]=g;sp.loader.exec_module(g);ex=set((HERE/'excluded.txt').read_text().split());checks={}
    for bank,seed in SEEDS.items():
        g.SEED=seed;rows=list(g.generate(ex));ex.update(r['geometry'] for r in rows)
        for r in rows:r['name']=f'mandatory-{seed}-{r["name"]}'
        p=HERE/(bank+'-maps.jsonl');assert rows==lines(p);checks[bank]=digest(p)
    save(HERE/'bank-replay.json',dict(generator=digest(s),initial_exclusions=digest(HERE/'excluded.txt'),exact_maps=checks));print('regenerated',checks,flush=True)
if __name__=='__main__':main()
