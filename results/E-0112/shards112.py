"""H-04. Compute independent counterfactuals in disjoint map partitions.
No change to the network batch on a map, deterministic concatenation in original order.
"""
from reencode112 import *
import subprocess
CHECK=X/'checks/fork-partitions'/digest(Path(__file__))[:10]
PART_CODE=CODE_RE+forks.FOR_FILES+[Path(__file__)]
def split(workers,ids=range(960)):
    parts=[list(ids)[i::workers] for i in range(workers)]
    require(1<=workers<=4 and len(set(ids))==len(ids) and all(parts) and
            sorted(i for part in parts for i in part)==sorted(ids),'disjoint cover')
    return parts
def inspect_blocks(folder,items):
    source={}
    for i in items:
        p=folder/'rides'/(str(i)+'.json')
        require(read(p)['hash']==digest(p.with_suffix('.z')),'trace CRC')
        source[str(i)]=digest(p)
    return source
def control(k):
    cpu_only();root=CHECK/k;ref=fork_root(k,True)
    targets=read(ref/'verified.json')
    require(targets['registration']==digest(ref/'registration.json') and
               digest(ref/'data.z')==targets['data'] and read(encroot(k,True)/'verified.json')['detail']['mask_differences']==0,'reference')
    reference=json.loads(zlib.decompress((ref/'data.z').read_bytes()))
    ids=[0,1,7,30,51,116,304,512,765,959]
    reg=pin(root,dict(key=k,check='recollect disjoint shards in reverse shard order, with canonical features',
          reference=targets,indices=ids,fixed_actor=PV[k],order=split(2,ids)),
          PART_CODE+[ref/'verified.json',encroot(k,True)/'verified.json',P_REF[k]/'result.json',CASES])
    if not (root/'verified.json').is_file():
        with patch.object(forks,'view_data',canonical):
            for part in reversed(split(2,ids)):
                forks.prepare_forks(k,'hist',archival(PV[k]),read(CASES)['native'],root/'hist',part)
        value=inspect_blocks(root/'hist',ids)
        require(value=={str(i):reference['blocks'][str(i)]for i in ids},'changed bytes')
        save(root/'verified.json',dict(registration=reg,traces=value,partitioned=True))
    require(digest(root/'registration.json')==read(root/'verified.json')['registration'],'control')
    print(k,'ok',len(ids))
def register(k,n):
    proof=CHECK/k/'verified.json'
    require(read(proof)['registration']==digest(proof.parent/'registration.json'),'shard validation')
    root=fork_root(k,False)
    spec=dict(key=k,actor=PV[k],source=pair_input(pathspec(PV[k])),maps=read(LAYOUT/'verified.json')['raw'],
              panel=read(profile_base(k,False)/'verified.json')['raw'],corrected=read(encroot(k,False)/'verified.json')['raw'],
              rule='H-17 canonical feature order, H-04 independent shards. Merge ordered 0..959. No re-batching of rollouts.',
              splits=split(n),control=digest(proof))
    return paired_register(root,spec,PART_CODE+raw_inputs()+[proof])
def one(k,arm,n):
    cpu_only()
    # The publisher registers the strict training device. This worker performs CPU inference only.
    root=fork_root(k,False)
    signed=read(root/'registration.json');spec=signed['spec']
    require(spec['archive']==read(A/'seal.json'),'seal')
    for f,h in signed['source'].items():require(digest(D/f)==h,'changed code '+f)
    reg=digest(root/'registration.json')
    parent=pathspec(PV[k])
    parts=split(len(spec['splits']));require(parts==spec['splits'],'partition contract')
    ids=parts[n]
    files=[*raw_inputs(),*layout_files(arm),*plan_input(),*packed_parent(parent,arm),*view_files(k,arm),*re_files(k,arm)]
    opened=own_input(root,arm,files)
    require(spec['corrected']==bundle(encroot(k,False),arm)[1]['raw'],'canonical orders')
    current=source_receipt(parent,arm)
    require(spec['actor']==PV[k] and receipt(current[0])==spec['source'] and spec['panel']==bundle(profile_base(k,False),arm)[1]['raw'],'parent')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'data')
    with patch.object(forks,'view_data',canonical):
        forks.prepare_forks(k,arm,current[1]['net'],rows['family']['native'],root/arm,ids)
    signature=inspect_blocks(root/arm,ids)
    save(root/arm/f'input-{n}.json',sorted(opened))
    save(root/arm/f'shard-{n}.json',dict(registration=reg,proof=signature))
def merge(k,arm):
    root=fork_root(k,False);plan=read(root/'registration.json');proof={}
    for n,ids in enumerate(plan['spec']['splits']):
        stamp=read(root/arm/f'shard-{n}.json')
        require(stamp['registration']==digest(root/'registration.json') and stamp['proof']==inspect_blocks(root/arm,ids),'shard proof')
        require(not proof.keys()&stamp['proof'].keys(),'overlap')
        proof.update(stamp['proof'])
    require(set(proof)==set(map(str,range(960))),'partition')
    def prohibit(*args,**kwargs):raise ValueError('recomputation of missing record')
    with patch.object(forks,'collect_one',prohibit):bind_fork(k,arm)
    require(proof==bundle(root,arm)[0]['blocks'],'all proofs')
def launch(k,n):
    reg=register(k,n);root=fork_root(k,False);jobs=[]
    require(not (root/'STOP').exists(),'resolve prior interruption')
    for i in range(n):
        for arm in 'AB':
            path=root/arm/f'shard-{i}.json'
            if path.exists():
                require(read(path)['registration']==reg,'old worker')
                continue
            with (root/(f'{arm}-part{i}-'+utc().replace(':','-')[:19]+'.log')).open('xb') as f:
                p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',__file__,k,arm,str(i)],stdout=f,stderr=subprocess.STDOUT)
                jobs.append((i,arm,p))
    print(utc(),k,'started',[(i,a,p.pid)for i,a,p in jobs],flush=True)
    codes=[(i,a,p.wait())for i,a,p in jobs]
    require(not any(c for i,a,c in codes),str(codes))
    run_pair(Path(__file__),root,[k,'merge'])
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    for k in phase.split(','):
        require(k in ('A47','S47','W48'),'phase')
        if mode=='control':control(k)
        elif mode=='run':launch(k,int(sys.argv[3]))
        elif mode=='merge':merge(k,sys.argv[3])
        else:one(k,mode,int(sys.argv[3]))
