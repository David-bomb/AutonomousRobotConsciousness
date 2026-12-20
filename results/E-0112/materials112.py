from retry112 import *
LAYOUT=X/'layout'
LABELS=X/'calibration'
def encode_material(info):
    return json.dumps(info,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
def layout_files(arm,folder=LAYOUT):
    return [folder/'registration.json',folder/arm/'data.z',folder/arm/'done.json',*peer_inputs(folder,['complete'])]
def bundle(folder,arm):
    a,b=[read(folder/'sync'/s/'complete.json') for s in ('A','B')]
    require(a==b==read(folder/arm/'done.json') and a['registration']==digest(folder/'registration.json'),'corpus not paired')
    f=folder/arm/'data.z'
    require(a['encoded']==digest(f),'data hash')
    raw=zlib.decompress(f.read_bytes())
    require(a['raw']==sha(raw),'material hash')
    return json.loads(raw),a
def close(folder,arm,reg,payload,details):
    dest=folder/arm;raw=encode_material(payload)
    report=dict(registration=reg,encoded=save(dest/'data.z',zlib.compress(raw,3)),raw=sha(raw),detail=details)
    print(utc(),arm,report['raw'],details,flush=True)
    save(dest/'done.json',report);wait_peer(folder,arm,'complete',report)
    bundle(folder,arm)
def register(folder):
    spec=dict(stage=folder.name,arm='A/B',closed='no access',code='deterministic training-only release')
    data=[*RETRY_CODE,Path(__file__),X/'checks/training-ids.json',X/'early/registration.json',*raw_inputs()]
    if folder==LAYOUT:
        a,b=[read(X/'early/sync'/arm/'B00.json') for arm in ('A','B')]
        require(a==b,'not paired B00');spec['plans']=a['schedule']
    else:
        require(folder==LABELS,'phase')
        p,s=[early_source(arm)[0] for arm in ('A','B')];require(p==s,'B12')
        spec.update(teacher=p,layout=read(LAYOUT/'verified.json')['raw'],evaluation='720 train in blocks of 16, greedy then 8 samples at each .25 and .5 for failures, frozen CPU',
            seed=103064,condition='individual calibration by own B12')
    print(folder,paired_register(folder,spec,data),flush=True)
def work(folder,arm):
    setup()
    reg,spec=registered_spec(folder)
    other=peer_inputs(folder,['complete'])
    if folder==LAYOUT:
        opened=own_input(folder,arm,[*pool_inputs(arm),*other])
        base,fam,ids,rejected=own_pools(arm)
        require(sha(pack(read(X/'early'/arm/'pools.json')))==spec['plans'],'plan')
        extra=geometry(base,fam,ids)
        data=dict(base=base,family=fam,retry=ids,extra=extra,rejected=rejected)
        report=dict(base={k:len(v) for k,v in base.items()},rejected=len(rejected),family={k:len(v) for k,v in fam.items()},extras=sizes(extra),
                keys={k:sha(pack(data[k])) for k in data})
    else:
        opened=own_input(folder,arm,[*other,*layout_files(arm),*parent_files(X/'early',arm,'B12')])
        data,a=bundle(LAYOUT,arm)
        key,state=early_source(arm)
        require(a['raw']==spec['layout'] and key==spec['teacher'],'changed input')
        rows=rows_of(data['family'])
        before=fingerprint(state)
        with torch.inference_mode():out=calibrate(state['net'],rows,data['retry'],folder/arm/'batches')
        require(before==fingerprint(state),'frozen teacher')
        data=out;report=dict(counts=dict(Counter(out.values())),teacher=key,batch=digest(folder/arm/'batches/labels.json'))
    report['raw_inputs']=sorted(v for v in opened if not v.startswith(name(X)+'/'))
    save(folder/arm/'read-set.json',sorted(opened))
    close(folder,arm,reg,data,report)
if __name__=='__main__':
    folder={'maps':LAYOUT,'labels':LABELS}[sys.argv[1]]
    if sys.argv[2]=='run':
        register(folder);run_pair(Path(__file__),folder,[sys.argv[1]])
    else:work(folder,sys.argv[2])
