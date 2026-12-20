"""Independent, content-addressed ZIP64 archive. Every stored body and original is checked."""
from scope112 import *
import zipfile,shutil,time
def create():
    inv=read(X/'inventory.json')
    # Panels are cached observations. Intermediate rollback copies are separate from
    # named release points. Keep all frozen policies and each completed generation.
    skip={}
    for f in list(inv):
        if '/panels/' in f or (f.endswith('/state.pt') and '/generations/' in f and
                not ((D/f).with_name('receipt.json').is_file() and read((D/f).with_name('receipt.json')).get('closed'))):
            skip[f]=inv.pop(f)
    save(X/'ephemeral-excluded.json',skip)
    print('archiving',len(inv),sum(inv.values()),'cache and nonfinal states skipped',len(skip),sum(skip.values()))
    # Explicit non-recursive additions to the inventory.
    for p in (list((e(101)/'grpo-adaptive-distance').glob('b???/map-decisions.json'))+
              [e(96)/'legacy-blocks.json',e(96)/'seed-revision.json',e(99)/'registration.json',e(95)/'data/manifest.json',X/'inventory.json',X/'scope112.py',Path(__file__),X/'inventory112.py',X/'dependencies.json',X/'graph112.py',X/'ephemeral-excluded.json']):
        if permitted(p) and p.is_file():inv[name(p)]=p.stat().st_size
    A.mkdir(exist_ok=True)
    require(not (A/'seal.json').exists(),'sealed')
    body=A/'before.zip'; index={}; blobs=set()
    with zipfile.ZipFile(body,'x',allowZip64=True) as z:
        for i,(f,n) in enumerate(sorted(inv.items())):
            p=D/f
            require(permitted(p) and p.is_file() and p.stat().st_size==n,f)
            raw=p.read_bytes()
            h=sha(raw)
            if h not in blobs:
                if i%100==0:require(shutil.disk_usage(D).free>2.5e9,'space')
                z.writestr('b/'+h,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
                blobs.add(h)
            index[f]=dict(size=n,sha256=h)
            if not (i+1)%5000:print('saved',i+1,len(inv),z.fp.tell())
        manifest=dict(utc=utc(),study='E-0112',root=D.as_posix(),files=index,unique=len(blobs),objects='b/<sha256>',note='Each file restores to its relative name. Historical state.pt is not evidence for any other budget. See dependencies.json. No evaluation panels except dev.')
        z.writestr('manifest.json',pack(manifest),compress_type=zipfile.ZIP_DEFLATED,compresslevel=1)
    return dict(manifest=save(A/'manifest.json',manifest),zip=digest(body),bytes=body.stat().st_size,objects=len(blobs),files=len(index))
def verify(s):
    require(digest(A/'manifest.json')==s['manifest'] and digest(A/'before.zip')==s['zip'],'archive')
    m=read(A/'manifest.json'); done=set()
    with zipfile.ZipFile(A/'before.zip') as z:
        require(z.read('manifest.json')==pack(m),'manifest')
        for f,r in m['files'].items():
            h=r['sha256'];p=D/f
            require(p.stat().st_size==r['size'] and digest(p)==h,'changed '+f)
            if h not in done:
                a=z.read('b/'+h)
                require(len(a)==r['size'] and sha(a)==h,'zip '+f);done.add(h)
        require(len(done)==s['objects']==len(z.namelist())-1,'count')
    print('verified',s)
if __name__=='__main__':
    if len(sys.argv)>1:
        s=read(A/'seal.json');verify(s);save(X/('recheck-'+sys.argv[1]+'.json'),dict(utc=utc(),seal=digest(A/'seal.json'),**s))
    else:
        s=create();verify(s);save(A/'seal.json',s)
