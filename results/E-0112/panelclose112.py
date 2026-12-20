"""H-28. Use the JSON array representation of the four training score triples before the unchanged peer check.
Recovery only signs an already complete, identically replayable register. No inference and no rewriting incident data.
"""
from scope112 import *
import collections,math,copy,ast,zlib
from unittest.mock import patch
import panels112 as src,walkproof112 as physics,early112
HERE=Path(__file__)
BASE=X/'checks/panel-exchange'/digest(HERE)[:10]
BACKUP=X/'checks/panel-incident/failed'
SAVED='bb1e6385e4cca11a2d28f2fa4d18532741e2b43adba72bdb7911adf4d5ff9f03'
ACTORS=('leader34','candidate1','candidate2','candidate3')
def canonical(detail):
    require(set(detail)=={'chosen','counts'} and set(detail['counts'])==set(ACTORS),'panel fields')
    selection=detail['chosen']
    require(type(selection)is list and len(set(selection))==len(selection)==2 and set(selection)<=set(src.RECIPES),'nominees')
    counts={}
    for name_,triple in detail['counts'].items():
        require(type(triple)in (tuple,list) and len(triple)==3,'score triple')
        n,r,steps=triple
        require(type(n)is int and 0<=n<=960 and type(r)is float and math.isfinite(r) and 0<=r<=n and type(steps)is int and steps<0,'score values')
        counts[name_]=[n,r,steps]
    return dict(chosen=selection,counts=counts)
def fixed_close(folder,arm,reg,payload,details):
    d=canonical(details)
    require(pack(d)==pack(details) and pack(d)==pack(dict(chosen=payload['chosen'],counts=payload['totals'])),'panel serialization')
    return src_close(folder,arm,reg,payload,d)
src_close=src.close
def future(mode):
    require(not (src.PANELS/'STOP').exists(),'resolve prior refusal separately')
    with patch.multiple(src,close=fixed_close,PANEL_CODE=src.PANEL_CODE+[HERE]):
        if mode=='run':
            src.panel_inputs(False);src.run_pair(HERE,src.PANELS,['fresh'])
        else:
            require(mode in 'AB' and read(src.PANELS/'registration.json')['source'][name(HERE)]==digest(HERE),'unbound fix')
            src.panel_run(mode)
def score(rows):
    return sum(r['success']for r in rows),sum(r['actual_return']for r in rows),-sum(r['steps']for r in rows)
def agreement(report,a,b,body):
    require(pack(report)==pack(a)==pack(b),'exchange mismatch')
    require(report['encoded']==sha(body)and report['raw']==sha(zlib.decompress(body)),'bytes')
    require(canonical(report['detail'])==report['detail'],'representation')
def controls(root,actual,body):
    marker=dict(stage='complete')
    def trial(tag,own,peer,fail):
        d=BASE/'trials'/tag
        save(d/'sync/B/complete.json',peer)
        try:early112.wait_peer(d,'A','complete',own)
        except ValueError as ex:
            require(str(ex)=='first mismatch complete' and fail,'wrong refusal')
            r=read(d/'A/divergence.json')
            require(r['stage']=='complete' and r['own']==json.loads(pack(own)) and r['peer']==peer,'counterexample')
        else:require(not fail,'false match')
        return fail
    probes={}
    sample={'score':(1,.99,-10)}
    probes['minimal']=trial('minimal',sample,json.loads(pack(sample)),True)
    before=copy.deepcopy(actual)
    before['detail']['counts']={k:tuple(v)for k,v in before['detail']['counts'].items()}
    require(before!=actual and pack(before)==pack(actual),'cause')
    probes['actual']=trial('actual',before,actual,True)
    fixed=dict(before,detail=canonical(before['detail']))
    probes['correction']=trial('correction',fixed,actual,False)
    agreement(fixed,actual,actual,body)
    # Verify the exact close adapter against the unmodified close(), wait_peer() and bundle() in a disposable local copy.
    temp=BASE/'trials/copy'
    require(save(temp/'registration.json',read(root/'registration.json'))==actual['registration'],'fixture')
    save(temp/'sync/B/complete.json',actual)
    payload=json.loads(zlib.decompress(body))
    fixed_close(temp,'A',actual['registration'],payload,before['detail'])
    require(read(temp/'A/done.json')==actual and digest(temp/'A/data.z')==actual['encoded'],'copied payload')
    for case in ('winner','amount','reward','command','shape','registration','encoded','raw','missing','binary'):
        bad=copy.deepcopy(actual);d=bad['detail'];x=d['counts']['leader34'];data=body
        if case=='winner':d['chosen'].reverse()
        elif case=='amount':x[0]+=1
        elif case=='reward':x[1]=math.nextafter(x[1],0.)
        elif case=='command':x[2]-=1
        elif case=='shape':x.pop()
        elif case=='missing':del d['counts']['candidate2']
        elif case=='binary':data=body[:-1]+bytes([body[-1]^1])
        else:bad[case]='0'*64
        try:agreement(bad,actual,actual,data)
        except ValueError:pass
        else:raise ValueError('accepted '+case)
        probes[case]='refused byte mismatch'if case=='binary'else trial(case,fixed,bad,True)
    for case,value in [('boolean',True),('float',float(actual['detail']['counts']['leader34'][0]))]:
        bad=copy.deepcopy(actual['detail']);bad['counts']['leader34'][0]=value
        try:canonical(bad)
        except ValueError:probes[case]='bad type'
        else:raise ValueError('accidental coercion')
    return probes
def verify_arm(arm,root,spec,order,pools,rows,lengths):
    home=root/arm
    payload,r=src.bundle(root,arm)
    d=read(home/'divergence.json');log,=root.glob(arm+'-*.log')
    require('ValueError: first mismatch complete' in log.read_text('utf-8-sig')and d==dict(stage='complete',own=r,peer=r),'different interruption')
    pos=src.panel_origins();states={}
    for k,a in pos.items():
        m,st=src.source_receipt(a,arm)[:2]
        require(src.receipt(m)==spec['parents'][k],'weight state '+k)
        states[k]=st['net']
    # Check each mixture from the parent tensors in the registered FP64 order on CPU.
    require(spec['recipes']==src.RECIPES and spec['roles']==src.ROLES and spec['order']==list(src.RECIPES),'recipe')
    for k,ratios in src.RECIPES.items():
        by={}
        for n,v in states['leader34'].items():
            z=src.torch.zeros_like(v,device='cpu',dtype=src.torch.float64)
            for role,w in ratios.items():z+=states[spec['roles'][role]][n].to(device='cpu',dtype=src.torch.float64)*w
            by[n]=z.to(v.dtype)
        require(src.initial_weights(by)==payload['weights'][k],'blend '+k)
    cases={};totals=collections.Counter()
    def group(key,bucket):
        train=bucket=='train'
        ids=order if train else pools[bucket]
        prefix='service-specialists/'+key+'/train/' if train else 'service-source-transfer/candidates/'+key+'/'+bucket+'/'
        data=[]
        for i in range(0,len(ids),20):
            path=prefix+format(i,'04d'if train else'03d')+'.json'
            f=home/path
            require(digest(f)==payload['files'][path] and path not in cases,'batch '+path)
            cases[path]=digest(f)
            for tid,r in zip(ids[i:i+20],read(f),strict=True):
                totals.update(physics.audit(physics.Arena(rows[tid]),r,lengths[tid]))
                data.append(r)
        return data
    whole={k:group(k,'train')for k in ACTORS}
    ranks={k:score(group(k,'fit'))for k in spec['order']}
    winners=sorted(ranks,key=ranks.get,reverse=True)[:2]
    confirm={k:score(group(k,'selection'))for k in winners}
    for role,actor in spec['roles'].items():
        lookup=dict(zip(order,whole[actor],strict=True))
        for name_,target in [('fit',ranks),('selection',confirm)]:
            target[role]=score([lookup[v]for v in pools[name_]])
    counts={k:score(a) for k,a in whole.items()}
    require(cases==payload['files'] and len(cases)==228 and totals['rides']==4560,'orders')
    for key,item in [('fit',ranks),('selection',confirm),('totals',counts),('chosen',winners)]:
        require(pack(item)==pack(payload[key]),'score '+key)
    normal=canonical(dict(chosen=winners,counts=counts))
    require(pack(normal)==pack(r['detail'])and r['registration']==digest(root/'registration.json'),'counts')
    return dict(files=sha(pack(cases)),measure=totals,report=r)
def recover(publish):
    root=src.PANELS
    require(digest(BACKUP/'files.json')==SAVED and read(root/'STOP')['returncode']==1,'frozen incident')
    backup=read(BACKUP/'files.json')
    require(len(backup)==475 and all(digest(X/k)==h==digest(BACKUP/k)for k,h in backup.items()),'changed after refusal')
    src.torch.set_num_threads(1)
    reg=read(root/'registration.json');spec=reg['spec']
    require(all(digest(D/k)==h for k,h in reg['source'].items()),'code changed')
    parts=src.panel_ref()/'partition.json'
    require(digest(parts)==spec['split'],'split')
    partition=read(parts);pools=partition['split']
    rows={r['task_id']:r for r in physics.curriculum()['family']['native']}
    require(len(rows)==960 and src.panel_split(rows,set(partition['used']))==pools,'IDs')
    _,lengths=physics.materials()
    a,b=(verify_arm(s,root,spec,list(rows),pools,rows,lengths) for s in 'AB')
    require(a==b,'physics or material disagreement')
    r=a['report']
    blobs=[(root/s/'data.z').read_bytes() for s in 'AB']
    require(blobs[0]==blobs[1],'raw payload')
    for s in 'AB':agreement(r,read(root/s/'done.json'),read(root/'sync'/s/'complete.json'),blobs[0])
    probes=controls(root,r,blobs[0])
    evidence=save(BASE/'before.json',dict(source=digest(HERE),incident=SAVED,checked=a,files_per_arm=228,tests=probes,
        scope='No new trips. Both training scores and encoded files were identical. Counts restored from independent physical replays.'))
    print(name(BASE),evidence,a['measure'],probes,flush=True)
    if publish:
        require(sys.argv[2]==evidence,'approved evidence')
        require(all(digest(X/k)==h for k,h in backup.items()),'entry mutated')
        published=save(root/'verified.json',r)
        save(BASE/'verified.json',dict(before=evidence,publication=published,refusal=digest(root/'STOP'),preserved=len(backup)))
        print('published',published)
if __name__=='__main__':
    if sys.argv[1]=='fresh':future(sys.argv[2])
    else:
        require(sys.argv[1]in ('check','publish'),'mode')
        recover(sys.argv[1]=='publish')
