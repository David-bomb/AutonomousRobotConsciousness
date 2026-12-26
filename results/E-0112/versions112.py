from scope112 import *
import zipfile,ast
dest=X/'archive-versions'
def run():
    dest.mkdir(exist_ok=True)
    path=dest/'before.zip';ver={};m={}
    files=set()
    for i in (106,107,108,109,110,111):
        for d in e(i).glob('archive*/registered'):
            files.update(d.glob('*.py'))
    src=F/'post48/0'
    rec=read(src/'result.json')
    for f,h in rec['files'].items():
        p=src/f
        require(permitted(p) and digest(p)==h,f)
        files.add(p)
    for f in ('post48/0/returns.npy','turntune48/eachnativefull/16/fit.json','turntune48/eachnativefull/16/weights.pt','turntune48/registration.json','wake48/all7/0/weights.pt','post48/0/result.json','post48/0/registration.json'):
        files.add(F/f)
    files.update([e(110)/'controls/N49/closed.json',e(110)/'runs/N49-hist/16/state.pt',Path(__file__)])
    for p in (e(110)/'archive-v1/registered').glob('*.py'):
        q=F/p.name
        require(digest(p)==read(e(110)/'archive-v1/manifest.json')['code'][p.name],p.name)
        def funcs(a):
            return {n.name:ast.dump(n) for n in ast.parse(a.read_text(encoding='utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        a,b=funcs(p),funcs(q)
        ver[p.name]=dict(old=digest(p),current=digest(q),changed=[k for k in a if b.get(k)!=a[k]],same=[k for k in a if a[k]==b.get(k)],added=sorted(b.keys()-a.keys()))
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(files):
            b=p.read_bytes();m[name(p)]=sha(b);z.writestr(name(p),b)
        z.writestr('manifest.json',pack(m))
    with zipfile.ZipFile(path) as z:
        for f,h in m.items():require(sha(z.read(f))==digest(D/f)==h,f)
    print('versions',len(m),save(dest/'seal.json',dict(archive=digest(path),manifest=save(dest/'manifest.json',m),versions=save(dest/'versions.json',ver))))
if __name__=='__main__':run()
