"""H-17. Re-encode the public observations in E-0103 order. Stage exact CPU layout independent of rollout width."""
from tailplan112 import *
import forkpanel112 as forks
CODE_RE=TAIL_CODE+[Path(__file__),F/'service_head46.py']
ORDER={'A47':(32,'head46'),'S47':(20,'train47'),'W48':(20,'post48/0'),'continuations':(20,None)}
def encroot(k,hist):
    return X/'checks/encoding'/digest(Path(__file__))[:10]/k if hist else X/'encoded'/k
def material_root(k,arm):return encroot(k,arm=='hist')/arm
@torch.inference_mode()
def prepare(k,arm,weights,rows):
    root=material_root(k,arm);z,tapes,stats=view_data(k,arm)
    require(stats['parent']==initial_weights(weights) and stats['inputs']==sha(pack(rows)),'same network')
    width,bankname=ORDER[k]
    if arm=='hist' and bankname:
        ref=F/bankname;meta=read(ref/'result.json')
        hashes=meta['features' if k=='S47' else 'files']
        require(meta['registration']==digest(ref/'registration.json') and digest(checked_index()[PV[k]])==read(ref/'registration.json')['actor'],'source '+k)
    actor=act.cpu_policy(weights)
    signals=[];qs=[];offset=0
    for start in range(0,960,width):
        examples=[]
        for i in range(start,start+width):
            sim=course.CourseRide(rows[i]);seen=set();t=tapes[i]
            for j,c in enumerate(t['commands']):
                v=sim.view()
                if v in seen:
                    require(not t['success'],'winning cycle');break
                seen.add(v);examples.append(observation(v))
                require(sim.step(int(c))[1]==(j+1==t['steps']),'prefix')
        x,q=features(actor,examples)
        region=slice(offset,offset+len(q))
        require(torch.equal(q.argmax(1),z['action'][region]) and torch.equal(x[:,544:],z['head'][region,544:]),'greedy action or geometry')
        if arm=='hist' and bankname:
            f=ref/f'{start:04d}.npz'
            v=read_probe(f,hashes[f.name])
            for field in ('index','step','action','won','head','q'):
                current=x if field=='head' else q if field=='q' else z[field][region]
                require(np.array_equal(v[field],current.numpy()),f'{k} {field} {f.name}')
                if field in ('head','q'):require(v[field].tobytes()==current.numpy().tobytes(),'bits '+field)
        signals.append(x);qs.append(q);offset+=len(q)
        if not start%(4*width):print(utc(),arm,k,start,offset,flush=True)
    require(offset==stats['rows'],'size')
    oldmask=mask_for(k,z);oldsecond=torch.argsort(z['q'],descending=True,stable=True)[:,1]
    delta={};metrics={}
    for key,parts in [('head',signals),('q',qs)]:
        last=z[key];v=torch.cat(parts)
        ids=torch.where(last.view(torch.int32).reshape(-1)!=v.view(torch.int32).reshape(-1))[0]
        delta[key+'_positions']=ids.numpy().astype(np.int32)
        delta[key+'_values']=v.flatten()[ids].numpy()
        metrics[key]=dict(bits=len(ids),numbers=int((last!=v).sum()),maximum=float((last-v).abs().max()),rows=int((last!=v).any(1).sum()),
            from_digest=fingerprint(last),to_digest=fingerprint(v))
        z[key]=v
    renewed=mask_for(k,z)
    facts=dict(changes=metrics,mask_differences=int((oldmask!=renewed).sum()),introduced=int((~oldmask&renewed).sum()),
               second=int((oldsecond!=torch.argsort(z['q'],descending=True,stable=True)[:,1]).sum()),rows=len(renewed),width=width,actor=stats['parent'],
               replayed=len(rows),historical_arrays_verified=bool(arm=='hist' and bankname))
    stamp=save_np(root/'delta.npz',delta)
    return dict(delta=stamp,base=stats,canonical=act.summary_tensor(z)),facts
def re_files(k,arm):
    return layout_files(arm,encroot(k,False))+[material_root(k,arm)/'delta.npz']
def canonical(k,arm):
    z,tapes,stats=view_data(k,arm)
    b=encroot(k,arm=='hist')
    if arm=='hist':
        summary=read(b/'verified.json')
        require(digest(b/'registration.json')==summary['registration'] and digest(b/'data.z')==summary['data'],'canonical receipt')
        values=json.loads(zlib.decompress((b/'data.z').read_bytes()))
    else:values,summary=bundle(b,arm)
    require(values['base']==stats,'original array receipts')
    patchdata=read_probe(b/arm/'delta.npz',values['delta'])
    for n in ('head','q'):
        vr=z[n].view(-1)
        vr[torch.from_numpy(patchdata[n+'_positions']).long()]=torch.from_numpy(patchdata[n+'_values'])
    require(act.summary_tensor(z)==values['canonical'] and torch.equal(z['q'].argmax(1),z['action']),'canonical tensor proof')
    return z,tapes,stats
def history_enc(k):
    cpu_only();root=encroot(k,True)
    p=PV[k];inputs=dict(trips=digest(profile_base(k,True)/'verified.json'),actor=digest(checked_index()[p]),train=digest(CASES),archive=digest(A/'seal.json'))
    reg=pin(root,inputs,CODE_RE)
    if not (root/'verified.json').is_file():
        payload,detail=prepare(k,'hist',archival(p),read(CASES)['native'])
        h=save(root/'data.z',zlib.compress(encode_material(payload),4))
        save(root/'verified.json',dict(registration=reg,data=h,detail=detail))
    canonical(k,'hist')
    print(k,'canonical',read(root/'verified.json')['detail'],flush=True)
def register_encode(k):
    spec=dict(key=k,actor=PV[k],source=pair_input(pathspec(PV[k])),maps=read(LAYOUT/'verified.json')['raw'],
              panel=read(profile_base(k,False)/'verified.json')['raw'],rule='CPU 32. Re-encode public views in sequential blocks of 32 or 20 maps.')
    return paired_register(encroot(k,False),spec,CODE_RE+raw_inputs())
def new_encoding(k,arm):
    setup();root=encroot(k,False);reg,spec=registered_spec(root)
    parent=pathspec(PV[k])
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*peer_inputs(root,['complete']),*packed_parent(parent,arm),*view_files(k,arm)])
    first=source_receipt(parent,arm)
    require(spec['actor']==PV[k] and receipt(first[0])==spec['source'] and spec['panel']==bundle(profile_base(k,False),arm)[1]['raw'],'source')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'maps')
    payload,details=prepare(k,arm,first[1]['net'],rows['family']['native'])
    save(root/arm/'reads.json',sorted(opened));close(root,arm,reg,payload,details)
    canonical(k,arm)
def canonical_targets(k,arm):
    with patch.object(forks,'view_data',canonical):return forks.read_forks(k,arm)
def bind_fork(k,mode):
    if mode=='control':
        # Existing A47 collection is independent of scores except argmax. Verify computed masks.
        require(read(encroot(k,True)/'verified.json')['detail']['mask_differences']==0,'need separate remeasurement')
        forks.hist_forks(k);canonical_targets(k,'hist');return
    if mode=='run':
        spec=dict(key=k,actor=PV[k],source=pair_input(pathspec(PV[k])),maps=read(LAYOUT/'verified.json')['raw'],
                panel=read(profile_base(k,False)/'verified.json')['raw'],corrected=read(encroot(k,False)/'verified.json')['raw'],
                rule='H-17. Re-encoded geometry and original batch order. All alternatives by corrected scores.')
        root=fork_root(k,False)
        paired_register(root,spec,CODE_RE+raw_inputs())
        run_pair(Path(__file__),root,[k,'fork']);return
    kroot=encroot(k,False)
    require(read(fork_root(k,False)/'registration.json')['spec']['corrected']==bundle(kroot,mode)[1]['raw'],'encoded parent')
    files=view_files(k,mode)+re_files(k,mode)
    with patch.object(forks,'view_data',canonical),patch.object(forks,'view_files',lambda *_:files):forks.new_forks(k,mode)
if __name__=='__main__':
    labels,stage,mode=sys.argv[1:4]
    for k in labels.split(','):
        if stage=='fork':bind_fork(k,mode)
        elif mode=='control':history_enc(k)
        elif mode=='run':register_encode(k);run_pair(Path(__file__),encroot(k,False),[k,stage])
        else:new_encoding(k,mode)
