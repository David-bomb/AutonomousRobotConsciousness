"""Independent 4x960 specialist and 6x120 mixture records, without loading the external nomination panels."""
from stock112 import *
import collections
PANELS=X/'policies'
PANEL_CODE=FRESH_CODE+[Path(__file__),X/'stock112.py',F/'service_specialists.py',F/'service_source_transfer.py',F/'same_parent_weight_means.py']
X32_NAME='grpo-g4-goal-count-all-extra-s95002-elite-transfer'
SPECIALISTS=F/'service-specialists'
TRANSFER=F/'service-source-transfer'
ROLES={'ancestor':'leader34','service':'candidate2','broad':'candidate1'}
RECIPES={'broad-service':{'broad':.5,'service':.5},'broad-leader':{'broad':.5,'ancestor':.5},
         'service-leader':{'service':.5,'ancestor':.5},'three':{'ancestor':1/3,'broad':1/3,'service':1/3}}
def panel_ref():
    return X/'checks/panels'/digest(Path(__file__))[:10]
def panel_origins():
    return dict(leader34=verified_transfer(ON/'A11',R34,65536),candidate1=own_graduate('H33'),
           candidate2=verified_transfer(PROVIDERS/X23,X32_NAME,65536),candidate3=verified_transfer(ON/'A11',R34,16384))
def recipe_data():
    spec=read(TRANSFER/'registration.json');native=native_input(read(CASES)['native'])
    selection=read(SPECIALISTS/'registration.json')['actors']
    for k,r in panel_origins().items():
        require(selection[k]['path']=='runs/'+r[1].removesuffix('-'+str(r[-1]))+'/'+str(r[-1]),'specialist')
    paths={k:selection[v]['path'] for k,v in ROLES.items()}
    require(spec['sources']==paths and all(spec['recipes'][k]==v for k,v in RECIPES.items()),'contract')
    occupied=set()
    for n,key in (('module-merge','split'),('elite-weight-merge','split'),('same-parent-weight-means','splits')):
        for v in read(F/n/'registration.json')[key].values():
            require(not occupied.intersection(v) and set(v)<=native.keys(),'partition')
            occupied.update(v)
    partition=panel_split(native,occupied)
    require(spec['split']==partition,'sampling')
    return selection,sorted(occupied),partition
def panel_split(native,occupied):
    splits={'fit':[],'selection':[]}
    for fam in sorted({r['family'] for r in native.values()}):
        rest=sorted(t for t,r in native.items() if r['family']==fam and t not in occupied)
        deck=random.Random('E103-native-service-synthesis/'+fam).sample(rest,24)
        splits['fit']+=deck[:12];splits['selection']+=deck[12:]
    require(len(set(splits['fit']+splits['selection']))==240 and len(occupied)==720,'partition')
    return splits
def panel_weights(states,k):
    rec=RECIPES[k];m={}
    for name_,v in states['ancestor'].items():
        def blend(device):
            z=torch.zeros_like(v,device=device,dtype=torch.float64)
            for s,w in rec.items():z+=states[s][name_].to(device=device,dtype=torch.float64)*w
            return z.to(device='cpu',dtype=v.dtype)
        m[name_]=blend('cpu')
        require(torch.equal(m[name_],blend('cuda')),'mixture')
    return m
def historical_panel_states():
    metadata,used,part=recipe_data()
    states={}
    for k,v in metadata.items():
        p=F/v['path']/'weights.pt';require(digest(p)==v['weights'],'frozen specialist')
        states[k]=torch.load(p,map_location='cpu',weights_only=True)['state']
    return states,used,part
def panel_inputs(hist):
    root=panel_ref() if hist else PANELS
    if hist:
        info,used,part=recipe_data()
        proof=save(root/'partition.json',dict(used=used,split=part))
        parents={k:q['weights'] for k,q in info.items()}
    else:
        parents={k:pair_input(r) for k,r in panel_origins().items()}
        proof=read(panel_ref()/'verified.json')['partition']
        require(proof==digest(panel_ref()/'partition.json'),'training partition')
    paired_register(root,dict(hist=hist,parents=parents,roles=ROLES,recipes=RECIPES,order=list(RECIPES),
        split=proof,top=2,seed=95002,device_policy='CPU inference, FP64 on CPU and CUDA mix, fresh float32 network',
        comparison='fixed roles + training-only rank, no held data'),[*PANEL_CODE,stock_proof()])
def panel_run(arm):
    setup();hist=arm=='hist'
    root=panel_ref() if hist else PANELS
    reg,spec=registered_spec(root)
    part=read(panel_ref()/'partition.json');require(digest(panel_ref()/'partition.json')==spec['split'],'partition')
    if hist:
        states,used,split=historical_panel_states()
        native=native_input(read(CASES)['native']);opened=set()
    else:
        src=panel_origins()
        opened=own_input(root,arm,[*layout_files(arm),*[p for x in src.values() for p in packed_parent(x,arm)],*peer_inputs(root,['complete'])])
        native=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        states={}
        for k,r in src.items():
            m,st=source_receipt(r,arm)[:2]
            require(receipt(m)==spec['parents'][k],'source')
            states[k]=st['net']
        split=panel_split(native,set(part['used']))
    require(split==part['split'],'partition changed')
    f=pair_env();outputs={};counts={};records={}
    def board(k,phase,items,net):
        path=(SPECIALISTS/k/'train' if phase=='train' else TRANSFER/'candidates'/k/phase).relative_to(F)
        allrides=[]
        for i in range(0,len(items),20):
            rows=[native[t] for t in items[i:i+20]]
            id=(path/(f'{i:04}.json' if phase=='train' else f'{i:03}.json')).as_posix()
            dest=root/arm/id
            if dest.is_file():
                batch=read(dest)
                require(len(batch)==len(rows),'count')
                # A partially produced panel may be checked but is never a substitute for an unobserved roll-out.
                require(batch==f.rides(net,rows,0.,95002),'repeat')
            else:batch=f.rides(net,rows,0.,95002)
            require([r['name'] for r in batch]==[r['name'] for r in rows],'identity')
            if hist:require(batch==read(F/id),'archived decisions '+id)
            outputs[id]=save(dest,batch);allrides.extend(batch)
        return allrides
    def score(data):return (sum(r['success'] for r in data),sum(r['actual_return'] for r in data),-sum(r['steps'] for r in data))
    for k in ('leader34','candidate1','candidate2','candidate3'):
        records[k]=board(k,'train',list(native),mknet(states[k]))
        counts[k]=score(records[k]);print(utc(),arm,k,counts[k],flush=True)
    by_name={v['name']:t for t,v in native.items()}
    for k,r in ROLES.items():
        records[k]={by_name[x['name']]:x for x in records[r]}
    leaders={key:states[k] for key,k in ROLES.items()}
    nets={};hashes={};fit={};sel={}
    for k in RECIPES:
        tensors=panel_weights(leaders,k);hashes[k]=initial_weights(tensors)
        if hist:
            old=torch.load(TRANSFER/'candidates'/k/'weights.pt',map_location='cpu',weights_only=True)['state']
            require(initial_weights(old)==hashes[k],'mix tensors')
        nets[k]=mknet(tensors);fit[k]=score(board(k,'fit',split['fit'],nets[k]))
    chosen=sorted(fit,key=fit.get,reverse=True)[:2]
    for k in chosen:sel[k]=score(board(k,'selection',split['selection'],nets[k]))
    for k in ROLES:
        for bucket,phase in ((fit,'fit'),(sel,'selection')):bucket[k]=score([records[k][t] for t in split[phase]])
    require(len(outputs)==228,'4*48+6*6')
    if hist:require(set(chosen)=={'broad-service','three'},'archived nomination')
    payload=dict(files=outputs,totals=counts,weights=hashes,fit=fit,selection=sel,chosen=chosen)
    if hist:
        value=save(root/'result.json',payload)
        save(root/'verified.json',dict(partition=spec['split'],source=value,registration=reg))
    else:
        save(root/arm/'read-set.json',sorted(opened));close(root,arm,reg,payload,dict(chosen=chosen,counts=counts))
    print(name(root),chosen,hashes)
if __name__=='__main__':
    if sys.argv[1]=='control':panel_inputs(True);panel_run('hist')
    elif sys.argv[1]=='run':panel_inputs(False);run_pair(Path(__file__),PANELS,[])
    else:panel_run(sys.argv[1])
