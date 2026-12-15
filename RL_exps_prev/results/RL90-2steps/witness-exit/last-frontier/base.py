import hashlib,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;LAB=P.parents[2];CORE=LAB/'projects/diplom-rl90';DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
RUN=DIP/'results/RL90-2steps';DEST=RUN/'witness-exit/last-frontier'
TRAIN=DIP/'results/E-0016/sequence/spatial/large.jsonl'
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,d):
    t=p.with_suffix('.partial');t.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8');t.replace(p)
