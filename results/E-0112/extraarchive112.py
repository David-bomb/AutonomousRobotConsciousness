"""H-23. Named releases missing from the first inventory. Append-only, no change to the original archive."""
from scope112 import *
import zipfile,shutil,collections
HERE=Path(__file__)
Z=X/'archive-supplement'
INDEX=D/'docs/experiments/E-0103-blocks.md'
BASE=A/'manifest.json'
def runs(s):
    found=re.findall(r'\.\./\.\./(results/E-0103/runs/[a-zA-Z0-9._-]+/[0-9]+)/dev/rides\.json',s)
    require(len(found)==len(set(found))==4833 and len(set(p.rsplit('/',1)[0]for p in found))==2281,'number of policies')
    return sorted(found)
def whitelist(v):
    require(re.fullmatch(r'results/E-0103/runs/[A-Za-z0-9_-]+/[0-9]+',v)and permitted(D/v),'invalid run')
    return D/v
def legal(p):
    require(permitted(p)and p.resolve()==p and not p.is_symlink()and p.is_file(),'regular path '+name(p))
def inputs():
    sealed=read(A/'seal.json');require(digest(BASE)==sealed['manifest'],'base')
    base=read(BASE)['files'];include={};other={};known={};meta=collections.Counter()
    def add(f,kind,h=None):
        legal(f);p=name(f);now=digest(f)
        require(not h or now==h,'registered mismatch '+p)
        if p in base:require(now==base[p]['sha256'],'base change')
        else:
            include[p]=dict(sha256=now,size=f.stat().st_size,role=kind,independent=h is not None)
        if h:known[p]=h
        meta[kind]+=1
    for bad in ['../closed','results/E-0103/runs/../1024','results/E-0103/runs/a/b/c','results/E-0103/runs/a/0/dev','results/E-0103/runs/abc/xyz']:
        try:whitelist(bad)
        except ValueError:pass
        else:raise ValueError('unsafe pattern')
    add(HERE,'source');add(INDEX,'index')
    lst=runs(INDEX.read_text('utf-8-sig'))
    missing=set();all103={}
    for v in lst:
        d=whitelist(v);p=d/'weights.pt';src=d/'dev/plan.json'
        legal(src);plan=read(src)
        require(len(plan['ids'])==100 and len(set(plan['ids']))==100 and all(t.startswith('e18-dev-')for t in plan['ids']),'dev contract')
        require(plan['greedy'] and re.fullmatch('[a-f0-9]{64}',plan['weights']),'dev policy')
        if name(p)in base:
            require(base[name(p)]['sha256']==plan['weights'],'incorrect original '+v)
        else:
            missing.add(d.parent.name)
            add(p,'E103 online weights',plan['weights'])
            add(d/'config.json','E103 config')
            add(src,'E103 dev weight receipt')
        all103[v]=plan['weights']
    registered=read(X/'resolved.json')['registrations']
    require(len(missing)==5 and not (set(registered)&missing),'changed consumers')
    for key in sorted(missing):
        require(key.startswith(('grpo-g4-native-archive-','grpo-g4-goal-count-dev-')),'unknown class')
        d=F/'runs'/key
        add(d/'state.pt','E103 online Adam state');add(d/'groups.jsonl','E103 training tape')
    warm=F/'native-archive-256'/'models'
    prior={v['sha256']for v in base.values()}
    for arm in ['original','shorter','expanded']:
        d=warm/arm/'models/warm'
        add(d/'state.pt','E103 offline Adam state')
        for n in (128,512,2048,8192):
            file=d/str(n)/'weights.pt';plan=file.parent/'dev/plan.json'
            if plan.is_file():
                legal(plan);p=read(plan);require(all(x.startswith('e18-dev-')for x in p['ids']),'offline dev')
                add(plan,'E103 offline receipt');h=p['weights']
            else:h=None
            add(file,'E103 offline weights',h)
    current=prior|{r['sha256']for r in include.values()}
    parents={}
    for key in sorted(missing):
        h=read(F/'runs'/key/'4096/config.json')['initial'];parents[key]=dict(hash=h,in_union=h in current)
    # E94-E95 are independent earlier releases, outside the VH-01 dependency graph.
    ref=e(94)/'checkpoint-bindings.json';add(ref,'E94 bindings');bound=read(ref)
    for k in sorted(set(bound).union({'C94-SPEED','C94-100-REINFORCE','C94-200-Q-CURVE-9405'})):
        require(re.fullmatch('C94-[A-Z0-9-]+',k),'C94 name')
        d=e(94)/'runs'/k
        conf=d/'config.json';add(conf,'E94 config')
        add(d/'initial.pt','E94 initial',read(conf)['initial_hash'])
        for p in d.glob('step-*.pt'):
            require(re.fullmatch(r'step-\d+\.pt',p.name),'C94 step')
            add(p,'E94 checkpoint',bound.get(k,{}).get('weights',{}).get(p.stem))
        for t in bound.get(k,{}).get('weights',{}):require(name(d/(t+'.pt'))in include or name(d/(t+'.pt'))in base,'C94 missing')
    add(e(95)/'matrix.json','E95 registration')
    for i in range(1,81):
        folder=e(95)/'runs'/f'C95-{i:03}'
        add(folder/'initial.pt','E95 initial')
        for d in sorted(folder.glob('s*-n*')):
            if not re.fullmatch(r's[0-9]+-n[0-9]+',d.name):continue
            f=d/'train-result.json';add(f,'E95 training receipt');u=read(f)
            add(d/'weights.pt','E95 checkpoint',u['weights'])
            # No E95 resumption in VH-01. Keep the release and the companion state hash separately.
            state=d/'state.pt.gz';legal(state)
            require(re.fullmatch('[0-9a-f]{64}',u['state']),'state hash')
            other[name(state)]={'sha256_training_receipt':u['state'],'size':state.stat().st_size}
    require(meta['E95 checkpoint']==280 and meta['E103 online weights']==20,'counts')
    return dict(base=sealed,files=include,scope=dict(online_count=len(lst),original_online=len(lst)-20,releases=sha(pack(all103)),
       signed=known,auxiliary_95=other,missing=sorted(missing),counts=meta,consumed_directly=sorted(missing&set(registered)),
       parent_receipts=parents,boundary='E94 and E95 independent older releases. E95 optimizer bundles are only referenced; no restore claim. No result or validation archives.'))
def verify():
    seal=read(Z/'seal.json');man=read(Z/'manifest.json')
    require(digest(Z/'manifest.json')==seal['manifest']and digest(Z/'before.zip')==seal['zip']and man['base']==read(A/'seal.json'),'seal')
    have=set()
    with zipfile.ZipFile(Z/'before.zip')as z:
        require(z.read('manifest.json')==pack(man),'index')
        for k,r in man['files'].items():
            f=D/k;legal(f);h=r['sha256']
            require(r['size']==f.stat().st_size and digest(f)==h,'live change '+k)
            if h not in have:
                body=z.read('b/'+h);require(len(body)==r['size'] and sha(body)==h,'archive '+k);have.add(h)
        require(len(have)==len(z.namelist())-1==seal['objects'],'count')
    print('verified',seal,flush=True)
    return seal
def create():
    plan=read(Z/'plan.json')
    require(not (Z/'seal.json').exists()and plan==inputs(),'plan changed')
    seen=set();p=Z/'before.zip'
    require(shutil.disk_usage(D).free>1_400_000_000+sum(r['size']for r in plan['files'].values()),'space')
    with zipfile.ZipFile(p,'x',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        for k,r in sorted(plan['files'].items()):
            h=r['sha256']
            if h in seen:continue
            body=(D/k).read_bytes();require(sha(body)==h,'changed since inventory')
            z.writestr('b/'+h,body);seen.add(h)
        meta=dict(utc=utc(),study='E-0112 H-23, post-start independent supplement',root=D.as_posix(),**plan)
        z.writestr('manifest.json',pack(meta))
    seal=dict(bytes=p.stat().st_size,zip=digest(p),files=len(plan['files']),objects=len(seen),manifest=save(Z/'manifest.json',meta))
    save(Z/'seal.json',seal);verify()
if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan=inputs();save(Z/'plan.json',plan)
        print(len(plan['files']),sum(r['size']for r in plan['files'].values()),plan['scope']['counts'],plan['scope']['parent_receipts'])
    elif sys.argv[1]=='create':create()
    else:
        require(sys.argv[1].isalnum(),'tag')
        save(Z/('verified-'+sys.argv[1]+'.json'),dict(utc=utc(),seal=verify()))
