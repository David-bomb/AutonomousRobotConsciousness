"""L-01/L-06. Same named NPY members in standard ZIP_LZMA. No change to a reader or any input value."""
from scope112 import *
import io,zipfile,zlib,numpy as np,shutil,tempfile
import liveviews112 as views
from unittest.mock import patch
ENTRY=Path(__file__)
CHECK=X/'checks/panel-lossless'/digest(ENTRY)[:10]
KEYS=('T46','A47','S47','W48','E50')
CONTROL=CHECK/'verified.json'
BASE=views.paired_register
def canonical(data):
    f=io.BytesIO();np.savez_compressed(f,**data);return f.getvalue()
def content(src):
    with zipfile.ZipFile(io.BytesIO(src))as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))and all(n.endswith('.npy')for n in z.namelist()),'ZIP integrity')
        return {k:z.read(k) for k in z.namelist()}
def repack(old):
    input_=content(old)
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w')as z:
        for name_,v in input_.items():z.writestr(zipfile.ZipInfo(name_),v,compress_type=zipfile.ZIP_LZMA)
    zipped=out.getvalue()
    require(list(content(zipped).items())==list(input_.items()),'NPY body')
    return zipped,[(k,len(v),sha(v)) for k,v in input_.items()]
def check_values(data,p,h):
    z=views.read_probe(p,h)
    require(list(z)==list(data),'order')
    for k,v in data.items():
        w=z[k]
        require(w.shape==v.shape and w.dtype==v.dtype and w.strides==v.strides and w.tobytes()==v.tobytes(),'different '+k)
def trial():
    sources={}
    for k in KEYS:
        p=views.profile_base(k,True)
        v=read(p/'verified.json')
        require(v['registration']==digest(p/'registration.json')and v['data']==digest(p/'data.z'),'reference')
        refs=json.loads(zlib.decompress((p/'data.z').read_bytes()))['blocks']
        require(sha(pack(refs))==v['detail']['signature'] and len(refs)==10,'vectors')
        item=max(refs,key=lambda b:b['n'])
        src=p/'hist/vectors'/item['file']
        require(digest(src)==item['sha'],'archive')
        sources[k]=[name(src),item['sha']]
    reg=views.pin(CHECK,dict(source=sources,test='maximum row count from each fixed parent, two encodings, exact NPY bytes and reader',
                             accepted='all checks pass and total ZIP size smaller',codec='ZIP_LZMA',numpy=np.__version__),
        [ENTRY,Path(views.__file__),X/'bankstart112.py',X/'paired112.py'])
    items={}
    with tempfile.TemporaryDirectory(dir=CHECK)as t:
        for k,(n,h) in sources.items():
            src=D/n;raw=src.read_bytes();data=views.read_probe(src,h)
            require(raw==canonical(data),'canonical control')
            encoded,detail=repack(raw)
            require(encoded==repack(raw)[0],'stability')
            p=Path(t)/(k+'.npz');new=save(p,encoded)
            check_values(data,p,new)
            items[k]=dict(source=h,sha=new,entries=detail,before=len(raw),after=len(encoded))
            print(k,len(raw),len(encoded),flush=True)
    stats=dict(before=sum(v['before']for v in items.values()),after=sum(v['after']for v in items.values()))
    require(stats['after']<stats['before'],'no savings')
    save(CONTROL,dict(registration=reg,tests=items,stats=stats))
    print(name(CONTROL),stats,flush=True)
def method():
    require(read(CONTROL)['registration']==digest(CHECK/'registration.json'),'control')
    for p,h in read(CHECK/'registration.json')['source'].items():require(digest(D/p)==h,'changed reader')
    return dict(control=digest(CONTROL),codec='ZIP_LZMA',limit='same member names, order, dtypes, shapes, strides and bytes',numpy=np.__version__)
def pack_panel(p,data):
    require(p.parent.name=='vectors'and p.is_relative_to(views.VIEWS)and p.parent.parent.name in ('A','B') and
       p.parent.parent.parent.name in KEYS and not any(v.dtype.hasobject for v in data.values()),'only fresh A/B feature panels')
    raw=canonical(data)
    compressed,members=repack(raw)
    require(shutil.disk_usage(D).free>1_000_000_000+len(compressed),'reserve')
    sig=save(p,compressed)
    check_values(data,p,sig)
    save(p.with_suffix('.proof.json'),dict(sha256=sig,source=sha(raw),before=len(raw),after=len(compressed),contents=members))
    return sig
def sign(root,spec,files):
    return BASE(root,dict(spec,lossless=method()),[*files,ENTRY,CONTROL])
def attest(k):
    root=views.profile_base(k,False)
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'unsealed')
    rec={}
    for arm in 'AB':
        b,_=views.bundle(root,arm)
        rows=[]
        for info in b['blocks']:
            p=root/arm/'vectors'/info['file'];r=read(p.with_suffix('.proof.json'))
            require(info['sha']==r['sha256']==digest(p),'object')
            v=views.read_probe(p,info['sha']);unpacked=canonical(v)
            require(sha(unpacked)==r['source']and len(unpacked)==r['before'] and
                list(content(unpacked).items())==list(content(p.read_bytes()).items()),'member')
            rows.append(r)
        require(len(rows)==10,'completeness')
        rec[arm]=rows
    require(rec['A']==rec['B'],'independent compression')
    out=dict(confirmed=digest(root/'verified.json'),files=rec['A'],
             before=2*sum(v['before']for v in rec['A']),after=2*sum(v['after']for v in rec['A']))
    save(CHECK/k/'verified.json',out);print(k,out['before'],out['after'])
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='check':trial()
    else:
        require(phase in KEYS,'phase')
        root=views.profile_base(phase,False)
        if sys.argv[2]=='run':
            with patch.object(views,'paired_register',sign):views.register_view(phase)
            views.run_pair(ENTRY,root,[phase]);attest(phase)
        elif sys.argv[2]=='attest':attest(phase)
        else:
            require(sys.argv[2]in ('A','B')and read(root/'registration.json')['spec']['lossless']==method(),'contract')
            with patch.object(views,'save_np',pack_panel):views.new_view(phase,sys.argv[2])
