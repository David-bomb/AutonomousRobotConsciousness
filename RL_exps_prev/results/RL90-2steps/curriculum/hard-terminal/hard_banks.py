from pathlib import Path
from hashlib import sha256
import gzip,json,os,re,sys
HERE=Path(__file__).resolve().parent
LAB=next((p for p in HERE.parents if (p/'orchestrator/workflow.py').is_file()),Path(os.getenv('RESEARCH_LAB','C:/Users/David/pers_projects/Codex_research_lab')))
DIP=next((p for p in HERE.parents if (p/'maze/environment.py').is_file()),Path(os.getenv('DIPLOM_ROOT','C:/Users/David/University/Diplom')))
RUN=DIP/'results/RL90-2steps';CONTACT=RUN/'contact/contact-values';SEQ=RUN/'service-sequence/second-contact'
DELAY=LAB/'projects/diplom-rl90-time-reserve/delay-values'; FRESH=DELAY/'fresh'
sys.path[:0]=[str(CONTACT),str(SEQ),str(DIP)]
from contact_banks import put,sha
import importlib
GEN=importlib.import_module('results.ARC-dot.source.ARC-stress-100.make_hard_maps')
KEY=re.compile(rb'"geometry"\s*:\s*"([a-f0-9]{64})"')
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def panel(split):return rows(HERE/(split+'-maps.jsonl'))
def register():
    source=json.loads((SEQ/'bank-registration.json').read_bytes())['old_inventory'];old=LAB/'projects/diplom-rl90'
    files=set(map(Path,source))|set(old.glob('*-hold/block-*.jsonl'))|set(old.glob('development-*/block-*.jsonl'))|set(old.glob('transfer-banks-*/block-*.jsonl'))
    for d in (SEQ,CONTACT,DELAY):files.update(d.glob('*-maps.jsonl'))
    files.update(FRESH.glob('*.jsonl'));files.add(DELAY/'excluded.txt')
    known=set();origins={}
    for f in sorted(files):
        if f.suffix=='.txt':ids=set(f.read_text().splitlines())
        else:
            with f.open('rb') as stream:ids={m[1].decode() for l in stream if (m:=KEY.search(l))}
        origins[str(f)]=[len(ids),sha256('\n'.join(sorted(ids)).encode()).hexdigest()];known|=ids
    with gzip.open(HERE/'exclusions.txt.gz','wt',encoding='ascii') as z:z.write('\n'.join(sorted(known))+'\n')
    seed=json.loads((HERE/'seed-amendment.json').read_bytes())['prospective_replacement'];rr={};used=set()
    for s in ('pick','hold-1','hold-2'):
        f=HERE/(s+'-maps.jsonl');GEN.SEED=seed[s]
        if not f.exists():
            generated=GEN.generate(known|used)
            with f.open('w',encoding='ascii',newline='\n') as stream:
                for r in generated:
                    r['name']='curriculum-'+str(seed[s])+'-'+r['name'];stream.write(json.dumps(r,separators=(',',':'))+'\n')
        maps=rows(f);ids={r['geometry'] for r in maps}
        assert len(ids)==len(maps)==100 and not ids&(known|used)
        assert all(sum(r['tier']==t for r in maps)==25 for t in ('H1','H2','H3','H4')) and all(GEN.geometry(r['grid'])==r['geometry'] for r in maps)
        used|=ids;rr[s]=dict(seed=seed[s],sha256=sha(f),geometry=sha256('\n'.join(sorted(ids)).encode()).hexdigest())
    put(HERE/'banks.json',dict(excluded=len(known),origins=origins,panels=rr,plan=sha(HERE/'plan.json'),amendment=sha(HERE/'seed-amendment.json'),generator=sha(Path(GEN.__file__))))
if __name__=='__main__':register()
