"""L-06. File system compression, current audit only. Independently hashed, no linked files or replacement."""
from scope112 import *
import tapespace112 as fs, subprocess,shutil
HERE=Path(__file__)
ROOT=X/'checks/disk'/digest(HERE)[:10]
CASES=('early','ppo','head','roads/parent','roads/endpoint','roads/decision','preparations/return-mc','preparations/conservative-mc','extra-coverage')
def isolation(p):
    stat=p.stat()
    require(p.resolve()==p and p.is_relative_to(X) and not p.relative_to(X).parts[0].startswith(('archive','portable','audit-source'))
       and stat.st_nlink==1 and not (stat.st_file_attributes&1024)and len(str(p))<245,'not isolated '+str(p))
def current():
    out={}
    for k in CASES:
        base=X/k;reg=digest(base/'registration.json')
        require(read(base/'verified.json')['registration']==reg,'settled only')
        for side in 'AB':
            for p in (base/side).glob('*/gen-*/state.pt'):
                block=p.parent
                if not (block/'COMMIT').is_file():continue
                isolation(p)
                require(digest(block/'receipt.json')==(block/'COMMIT').read_text('ascii'),'receipt')
                m=read(block/'receipt.json')
                require(m['identity']['registration']==reg and digest(p)==m['state'],'generation')
                if p.stat().st_size>=65536:out[name(p)]=m['state']
            for p in (base/side).rglob('*.json'):
                if p.stat().st_size<32768:continue
                isolation(p)
                out[name(p)]=digest(p)
    return out
def run():
    base=ROOT/'settled'
    spec=current()
    if not (base/'before.json').exists():
        save(base/'before.json',dict(utc=utc(),code=digest(HERE),free=shutil.disk_usage(D).free,files=spec,usage={k:fs.bytes_used(D/k) for k in spec}))
    saved=read(base/'before.json')
    require(spec==saved['files']and digest(HERE)==saved['code'],'unchanged')
    exe=Path(os.environ['SystemRoot'])/'System32/compact.exe';require(exe.is_file(),'NTFS')
    for n,h in spec.items():
        p=D/n
        isolation(p)
        if not (p.stat().st_file_attributes&2048):
            subprocess.run([str(exe),'/C','/Q',str(p)],check=True,stdout=subprocess.PIPE)
        require(digest(p)==h and p.stat().st_file_attributes&2048,'file content')
    require(current()==spec,'no change')
    out=dict(registered=digest(base/'before.json'),n=len(spec),before=sum(saved['usage'].values()),after=sum(fs.bytes_used(D/k)for k in spec),
             distinct=len({(D/k).stat().st_ino for k in spec}),states=sum(k.endswith('state.pt')for k in spec))
    require(out['n']==out['distinct'],'no deduplication')
    print(name(base),out,flush=True)
    save(base/'verified.json',out)
if __name__=='__main__':run()
