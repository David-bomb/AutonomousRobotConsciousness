"""H-29. Recheck archived weights, raw training inputs and development records after E-0112.
Do not open unrelated aggregate reports by name or by internal blob. Check the detached ZIP hash.
"""
from scope112 import *
import zipfile,collections
HERE=Path(__file__)
OUT=X/'checks/limited-seal'/digest(HERE)[:10]
MIX={'results/E-0103/service-specialists/result.json':'service_specialists.py',
     'results/E-0103/orientation37-sources/result.json':'orientation37_sources.py'}
SKIP={'result.json','summary.json','nominations.json','complete.json','check.json','screen.json','impact.json','selected.json'}
# Explicit older files used as training data in the E-0112 historical diagnostics.
USE={name(F/n/'result.json')for n in ['achieved-prefix-native','achieved-prefix-release','achieved34-train',
 'observed-eight-actions','remaining-native-rollouts','reverse-unreached-exploration','second-observed-reversal',
 'service-cut-native-bank','native-archive-256','side-passage-native-decisions']}
def group(k):
    p=Path(k);q=D/k
    require(not p.is_absolute()and name(q)==k and '..'not in p.parts and permitted(q),'restricted inventory key')
    if k in MIX:return 'mixed'
    if k.startswith('results/E-0103/')and p.name in SKIP and 'dev'not in p.parts and k not in USE:return 'report'
    if p.name.endswith(('.pt','.pt.gz','.pth','.safetensors','.ckpt')):return 'policy_or_state'
    if p.name.endswith(('.py','.h','.cpp','.cu','.c','.pyd')):return 'source'
    return 'other'
def plan():
    seal=read(A/'seal.json')
    require(digest(A/'manifest.json')==seal['manifest'],'base')
    m=read(A/'manifest.json');idx=m['files']
    sections={k:group(k)for k in idx}
    counts=collections.Counter(sections.values())
    require(len(idx)==seal['files'] and set(MIX)<idx.keys(),'old index')
    ignore={k for k,v in sections.items()if v in ('mixed','report')}
    blocked={idx[k]['sha256']for k in ignore}
    excluded={k:sections[k]for k in idx if idx[k]['sha256']in blocked}
    require(all(v in ('mixed','report')for v in excluded.values()),'mixed body alias')
    allowed={k:v for k,v in idx.items()if k not in excluded}
    require(len(set(v['sha256']for v in allowed.values()))+len(blocked)==seal['objects'],'isolation')
    require(all(v=='policy_or_state'for k,v in sections.items()if k.endswith(('.pt','.pt.gz','.safetensors','.pth','.ckpt'))),'incomplete model check')
    for k in MIX:
        require(group(k)=='mixed' and k not in allowed,'old aggregate')
    cfg=dict(original=digest(A/'seal.json'),program=digest(HERE),code={k:digest(F/v)for k,v in MIX.items()},
         allowed_index=sha(pack(allowed)),counts=counts,verify=len(allowed),excluded=excluded,excluded_blobs=len(blocked),
         scope='Original, immutable recovery archive includes historical summaries. Exclusions are conservative. Only the two identified mixed reports are positively classified here. No inference that every excluded report has external observations.')
    h=save(OUT/'scope.json',cfg)
    print(name(OUT),dict(counts),len(allowed),len(excluded),len(blocked),flush=True)
    return h,allowed,blocked,seal
def verify():
    h,allowed,blocked,seal=plan()
    dest=A/'before.zip'
    require(digest(dest)==seal['zip'] and dest.stat().st_size==seal['bytes'],'container')
    done=set();src=set();seen=collections.Counter()
    with zipfile.ZipFile(dest)as z:
        files=z.namelist()
        require(len(files)==len(set(files))==seal['objects']+1 and sha(z.read('manifest.json'))==seal['manifest'],'contents')
        for f,record in allowed.items():
            p=D/f;key=record['sha256']
            require(key not in blocked and group(f)not in ('report','mixed')and p.resolve()==p,'class')
            require(p.stat().st_size==record['size']and digest(p)==key,'original changed '+f)
            src.add(f);seen[group(f)]+=1
            if key not in done:
                v=z.read('b/'+key)
                require(len(v)==record['size']and sha(v)==key,'archive mismatch '+f)
                done.add(key)
            if len(src)%5000==0:print(utc(),len(src),len(done),flush=True)
        require(set(files)=={'manifest.json'}|{'b/'+t for t in blocked|done} and done.isdisjoint(blocked),'completeness')
    require(src==set(allowed),'files')
    result=dict(plan=h,archive=seal['zip'],objects_verified=len(done),source_files=len(src),source_names=sha(pack(sorted(src))),
        verified=seen,omitted_blobs=len(blocked),limit='Whole archive byte-identical. No fresh claim for current originals of detached aggregate reports.')
    save(OUT/'final.json',result);print(result)
if __name__=='__main__':
    require(sys.argv[1]in ('plan','final'),'action')
    verify()if sys.argv[1]=='final'else plan()
