import hashlib,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;LAB=P.parents[2];DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));RUN=DIP/'results/RL90-2steps'
OLD=RUN/'history-future/joint-w9';DST=RUN/'raw-replication/raw-h24'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,d):
    t=p.with_suffix('.partial');t.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8');t.replace(p)
