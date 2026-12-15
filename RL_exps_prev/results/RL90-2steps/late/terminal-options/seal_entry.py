"""Share the normal wave9 closure and add all assets actually read by the frozen late policy."""
import json,os
from hashlib import sha256
from banks import HERE,ROOT,SUITE,SOURCE,save
def digest(p):return sha256(p.read_bytes()).hexdigest()
def main():
    dest=SUITE/'late/terminal-options';parent=SUITE/'wave9';p=json.loads((parent/'seal.json').read_bytes());f=json.loads((HERE/'freeze.json').read_bytes());s=json.loads((HERE/'smoke-summary.json').read_bytes());files={};assert digest(parent/'seal.json')==f['parent']
    def inherited(file,h):
        file=file.resolve();assert file.is_relative_to(ROOT) and digest(file)==h,file;files[os.path.relpath(file,dest).replace('\\','/')]=h
    for n,h in p['files'].items():inherited(parent/n,h)
    inherited(parent/'seal.json',f['parent'])
    for n,h in f['runtime'].items():assert digest(HERE/n)==h;files[n]=h
    for n in ('freeze.json','selection.json','terminal_entry.py'):files[n]=digest(HERE/n)
    for n,h in s['runtime'].items():
        loc,key=n.split('/',1)
        if loc=='local':assert digest(HERE/key)==h;files[key]=h
        else:inherited(ROOT/key,h)
    extra={os.path.relpath((parent/n).resolve(),dest).replace('\\','/'):h for n,h in p['extra_train'].items()}
    extra[os.path.relpath(SOURCE,dest).replace('\\','/')]=digest(SOURCE)
    for n in ('first-train.jsonl','second-train.jsonl'):extra[n]=digest(HERE/n)
    save(HERE/'seal.json',dict(entry='terminal_entry',weights='selection.json',pythonpath=['.'],files=dict(sorted(files.items())),extra_train=extra,
        research_freeze=digest(HERE/'freeze.json'),parent_seal=f['parent'],smoke=dict(source='first-train.jsonl',sequences='smoke.jsonl',sha256=s['smoke'],n=s['n'],actions=s['actions'])))
    print('seal',digest(HERE/'seal.json'),len(files),flush=True)
if __name__=='__main__':main()
