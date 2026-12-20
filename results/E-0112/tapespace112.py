"""Use NTFS transparent compression on committed new E-0112 JSON lines only. Never touches a net, user file or historical run."""
from scope112 import *
import subprocess,ctypes,os
ROOT=X/'checks/tape-allocation'/digest(Path(__file__))[:10]
def bytes_used(p):
    u=ctypes.c_ulong(0);v=ctypes.windll.kernel32.GetCompressedFileSizeW(str(p),ctypes.byref(u))
    require(v!=-1,'size')
    return (u.value<<32)|(v&0xffffffff)
def approved():
    steps={}
    for folder in ('early','ppo'):
        root=X/folder
        require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'inactive verified runs only')
        for s in 'AB':
            for p in (root/s).glob('*/gen-*/tape.bin'):
                v=p.stat()
                if v.st_size<=131072:continue
                require(p.resolve()==p and p.is_relative_to(X/folder/s)and v.st_nlink==1 and not (v.st_file_attributes&1024),'isolated physical path')
                block=p.parent
                require(digest(block/'receipt.json')==(block/'COMMIT').read_text('ascii'),'generation')
                r=read(block/'receipt.json')
                with p.open('rb') as f:require(f.read(1)==b'{','only unencoded JSON lines')
                require(r['identity']['registration']==digest(root/'registration.json') and digest(p)==r['tape'],'registered content')
                steps[name(p)]=dict(sha=r['tape'],bytes=v.st_size)
    require(steps,'no settled traces')
    return steps
def run():
    steps=approved();before=ROOT/'before.json'
    if not before.is_file():save(before,dict(code=digest(Path(__file__)),files=steps,usage={k:bytes_used(D/k) for k in steps}))
    bound=read(before);require(bound['files']==steps,'changed input')
    exe=Path(os.environ['SystemRoot'])/'System32/compact.exe'
    require(exe.is_file(),'NTFS utility')
    for k,item in steps.items():
        p=D/k
        if not (p.stat().st_file_attributes&2048):
            subprocess.run([str(exe),'/C','/Q',str(p)],check=True,stdout=subprocess.PIPE)
        require(digest(p)==item['sha'] and p.stat().st_file_attributes&2048,'transparent compression')
    out=dict(registration=digest(before),files=len(steps),bytes=sum(r['bytes']for r in steps.values()),prior=sum(bound['usage'].values()),
             actual=sum(bytes_used(D/k)for k in steps),identical=(steps==approved()))
    require(out['identical'],'transparency')
    save(ROOT/'verified.json',out);print(name(ROOT),out)
if __name__=='__main__':run()
