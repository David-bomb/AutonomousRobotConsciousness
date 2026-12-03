from pathlib import Path
from hashlib import sha256
import gzip,json,os,sys
HERE=Path(__file__).resolve().parent
LAB=next((p for p in HERE.parents if (p/'orchestrator/workflow.py').is_file()),Path(os.getenv('RESEARCH_LAB','C:/Users/David/pers_projects/Codex_research_lab')))
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
RUN=DIP/'results/RL90-2steps';CUR=RUN/'curriculum/hard-terminal';DATA=LAB/'projects/diplom-rl90-curriculum/hard-terminal'
FRESH=LAB/'projects/diplom-rl90-time-reserve/delay-values/fresh';DEST=RUN/'reverse-gauge/reverse-choice'
sys.path[:0]=[str(CUR),str(DIP)]
from hard_banks import GEN,KEY,put,sha,rows
FIT=list(range(16))+[19,25,31,37]+list(range(60,72));VALID=list(range(8))
SEEDS={'pick':893349103,'hold-1':893349101,'hold-2':893349102}
def panel(s):return rows(HERE/(s+'-maps.jsonl'))
def main():
    known=set(gzip.open(CUR/'exclusions.txt.gz','rt',encoding='ascii').read().splitlines());old=LAB/'projects/diplom-rl90'
    files=set(CUR.glob('*-maps.jsonl'))|set(DATA.glob('*-maps.jsonl'))|set(old.glob('*-hold/block-*.jsonl'))|set(old.glob('development-*/block-*.jsonl'))|set(old.glob('transfer-banks-*/block-*.jsonl'))
    extra={}
    for f in sorted(files):
        with f.open('rb') as stream:ids={m[1].decode() for l in stream if (m:=KEY.search(l))}
        known|=ids;extra[str(f)]=[len(ids),sha256('\n'.join(sorted(ids)).encode()).hexdigest()]
    with gzip.open(HERE/'excluded.txt.gz','wt',encoding='ascii') as f:f.write('\n'.join(sorted(known))+'\n')
    inventory={};used=set()
    for s,seed in SEEDS.items():
        p=HERE/(s+'-maps.jsonl')
        if not p.exists():
            GEN.SEED=seed
            with p.open('w',encoding='ascii',newline='\n') as stream:
                for r in GEN.generate(known|used):
                    r['name']=f'reverse-{seed}-'+r['name'];stream.write(json.dumps(r,separators=(',',':'))+'\n')
        rr=rows(p);ids={r['geometry'] for r in rr}
        assert len(ids)==len(rr)==100 and not ids&(known|used)
        assert all(sum(r['tier']==t for r in rr)==25 for t in ['H1','H2','H3','H4']) and all(GEN.geometry(r['grid'])==r['geometry'] for r in rr)
        used|=ids;inventory[s]=dict(seed=seed,sha256=sha(p),geometry_sha256=sha256('\n'.join(sorted(ids)).encode()).hexdigest())
    put(HERE/'bank-registration.json',dict(excluded=len(known),ancestor_inventory=sha(CUR/'banks.json'),extra_sources=extra,banks=inventory,fit=FIT,validation=VALID,registration=sha(HERE/'registration.json')))
if __name__=='__main__':main()
