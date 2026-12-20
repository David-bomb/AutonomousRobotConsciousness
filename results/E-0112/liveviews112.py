"""Fresh greedy R45/R46/R47/R48 views on native train with per-shard checks & compressed features."""
from bankstart112 import *
import gzip,copy
VIEWS=X/'fresh-panels'
PV={'T46':'R45','A47':'R46','S47':'R47','W48':'R48','continuations':'W48','E50':'RN49'}
P_REF={'A47':F/'all46','S47':F/'near47','W48':F/'post48/0'}
P_CODE_LATE=S_FILES+[Path(__file__),*[F/(k+'.py') for k in ('service_train47','service_start48','service_post48','service_all46','service_near47','service_near48')]]
def profile_base(k,hist):
    return X/'checks/late-views'/digest(Path(__file__))[:10]/k if hist else VIEWS/k
def load_first():
    root=F/'start48'
    index=read(root/'result.json')
    require(index['registration']==digest(root/'registration.json') and read(root/'registration.json')['actor']==digest(checked_index()['R48']),'start48 actor')
    out=[]
    for i in range(0,960,8):
        f=root/f'{i:04d}.json.gz'
        require(digest(f)==index['files'][f.name],'start48 data')
        out.extend(json.loads(gzip.decompress(f.read_bytes()))[::4])
    require(len(out)==960,'trials')
    return out
def compare_profile(k,z,tapes):
    facts={}
    if k=='T46':
        ref=read(S_REF/'registration.json')
        require(ref['actor']==digest(checked_index()['R45']),'R45 actor')
    if k=='A47':
        ref=F/'entry46/native';files=read(ref/'result.json')['files'];tr={}
        for f,h in files.items():
            require(h==digest(ref/f),'A47 paths')
            for v in read(ref/f):tr[v['name']]=v
        require(len(tr)==960 and all(t==tr[t['name']] for t in tapes),'R46 greedy')
    if k=='S47':
        root=F/'train47'
        idx=read(root/'result.json');old=[]
        for i in range(0,960,20):
            p=root/f'{i:04d}.json'
            require(idx['files'][p.name]==digest(p),'S47 paths')
            old.extend(read(p))
        require(old==tapes,'R47 greedy')
    if k=='W48':
        tr=load_first()
        require([v['rides'][v['greedy']] for v in tr]==tapes,'R48 greedy')
    if k in ('W48','S47'):
        r=F/'train47' if k=='S47' else P_REF[k]
        hashes=read(r/'result.json')['features' if k=='S47' else 'files']
        offset=0;changed=Counter()
        for i in range(0,960,20):
            p=r/f'{i:04d}.npz';old=read_probe(p,hashes[p.name]);n=len(old['action'])
            for field in sorted(set(old)&set(z)):
                diff=old[field]!=z[field][offset:offset+n].numpy()
                changed[field]+=int(diff.sum())
                require(field in ('head','q') or not diff.any(),'feature '+field)
            offset+=n
        require(offset==len(z['head']),'views')
        facts.update(compared=offset,exact_field_differences=changed)
    return facts
def split_panel(root,z):
    refs=[]
    for i in range(0,960,96):
        choose=(z['index']>=i)&(z['index']<i+96)
        values={k:x[choose].numpy() for k,x in z.items()}
        p=root/'vectors'/f'{i:04d}.npz';h=save_np(p,values)
        refs.append(dict(file=p.name,sha=h,n=len(values['action'])))
    return refs
def view_files(k,arm):
    base=profile_base(k,False)
    data=bundle(base,arm)[0]
    return layout_files(arm,base)+[base/arm/'trips.json',base/arm/'panel.json']+[base/arm/'vectors'/d['file'] for d in data['blocks']]
def view_data(k,arm):
    root=profile_base(k,arm=='hist')
    if arm=='hist':
        seal=read(root/'verified.json')
        require(seal['registration']==digest(root/'registration.json') and seal['data']==digest(root/'data.z'),'panel source')
        info=json.loads(zlib.decompress((root/'data.z').read_bytes()))
    else:info,seal=bundle(root,arm)
    d=root/arm;stats=read(d/'panel.json')
    require(stats==info['stats'] and stats['tape']==digest(d/'trips.json'),'trip receipt')
    parts=[read_probe(d/'vectors'/v['file'],v['sha']) for v in info['blocks']]
    z={key:torch.from_numpy(np.concatenate([v[key] for v in parts])) for key in parts[0]}
    require(act.summary_tensor(z)==stats['summary'],'panel receipt')
    return z,read(d/'trips.json'),stats
@torch.inference_mode()
def prepare_panel(k,arm,weights,rows):
    root=profile_base(k,arm=='hist');dest=root/arm
    z,stats=act.live_panel(weights,rows,dest)
    tapes=read(dest/'trips.json')
    proof=compare_profile(k,z,tapes) if arm=='hist' else {}
    first=torch.where(z['step']==0)[0];idx=z['index'];a=z['action']
    require(torch.equal(idx[first],torch.arange(960)) and torch.equal(z['step'],torch.arange(len(idx))-first[idx]),'prefix')
    require(torch.equal(a,z['q'].argmax(1)) and sum(r['success'] for r in tapes)==stats['wins'],'tapes')
    refs=split_panel(dest,z)
    return dict(blocks=refs,stats=stats),dict(signature=sha(pack(refs)),rows=len(idx),wins=stats['wins'],commands=stats['commands'],
                repeats=stats['repeats'],network=stats['parent'],trip=stats['tape'],reference=proof)
def hist_view(k):
    cpu_only();root=profile_base(k,True)
    actor=PV[k]
    if k in P_REF:
        require(digest(checked_index()[actor])==read(P_REF[k]/'registration.json')['actor'],'source '+k)
    reg=pin(root,dict(teacher=actor,policy=digest(checked_index()[actor]),maps=digest(CASES),archive=digest(A/'seal.json')),P_CODE_LATE)
    if not (root/'verified.json').is_file():
        payload,details=prepare_panel(k,'hist',archival(actor),read(CASES)['native'])
        h=save(root/'data.z',zlib.compress(encode_material(payload),4))
        save(root/'verified.json',dict(registration=reg,data=h,detail=details))
    view_data(k,'hist')
    print(k,'checked',read(root/'verified.json')['detail'],flush=True)
def register_view(k):
    spec=dict(key=k,actor=PV[k],source=pair_input(pathspec(PV[k])),maps=read(LAYOUT/'verified.json')['raw'],
              rule='independent native training trajectories. CPU 96 rides / 32 examples. First occurrence of each public view.')
    return paired_register(profile_base(k,False),spec,P_CODE_LATE+raw_inputs())
def new_view(k,arm):
    setup();root=profile_base(k,False);reg,spec=registered_spec(root)
    parent=pathspec(PV[k])
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*peer_inputs(root,['complete']),*packed_parent(parent,arm)])
    first=source_receipt(parent,arm)
    require(spec['actor']==PV[k] and receipt(first[0])==spec['source'],'wrong parent')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'data')
    payload,details=prepare_panel(k,arm,first[1]['net'],rows['family']['native'])
    save(root/arm/'reads.json',sorted(opened));close(root,arm,reg,payload,details)
    view_data(k,arm)
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    for k in labels.split(','):
        if mode=='control':hist_view(k)
        elif mode=='run':register_view(k);run_pair(Path(__file__),profile_base(k,False),[k])
        else:new_view(k,mode)
