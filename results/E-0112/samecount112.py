"""M-02. Supplemental equal-16-groups diagnostic. Replay the exact first optimizer batch from all three frozen transforms."""
from whole112 import *
import whole112
LOC=X/'checks/service-equal'/digest(Path(__file__))[:10]
def get(k):
    root=M2/k
    out=read(root/'outcomes.json')
    require(out['registration']==digest(M2/'registration.json'),'design')
    start=obtain(root/'hist/E50-0',read(root/'transform.json'))
    runs=root/'hist/M1-1024'
    final=obtain(runs,read(runs/'contract.json'))
    require(receipt(start[0])==out['E50']['receipt'] and receipt(final[0])==out['M1']['receipt'],'snapshots')
    groups=[json.loads(line) for line in final[2].splitlines()]
    require(len(groups)>=16 and sum(g['applied']for g in groups[:16])==32,'first batch')
    return start,groups[:16],out
def execute():
    setup()
    fixtures={k:get(k)for k in TREAT}
    unique={tuple((v['task'],v['kind'])for v in g)for _,g,_ in fixtures.values()}
    require(len(unique)==1 and len(next(iter(unique)))==16,'first 16 tasks diverged')
    layout,rec=bundle(LAYOUT,'A')
    epochs={k:g[-1]['commands']for k,(_,g,_)in fixtures.items()}
    plan=dict(device=profile(torch),base=digest(M2/'registration.json'),layout=rec['raw'],parent={k:m[0]['weights'] for k,(m,_,_)in fixtures.items()},
           cuts=epochs,objective='exact same first 16 training tasks, 64 rides, one batch of 16 groups, two epochs. No cherry picking.',
           tasks=next(iter(unique)),seed=95002,stage=schedule()['M1'],archive=digest(A/'seal.json'))
    seal=pin(LOC,plan,[*END_CODE,Path(__file__),Path(whole112.__file__),*[M2/k/'outcomes.json'for k in TREAT]])
    results={};logs={}
    for k,(start,g,old) in fixtures.items():
        setup();folder=LOC/k
        res,s=prepared_online(folder,'hist','M1',seal,start,layout,dict(plan['stage'],thresholds=[epochs[k]]))
        require(res[0]['end']['groups']==16 and res[0]['end']['updates']==32 and res[2]==tape_text(g),'equal full batch')
        meta,records=evaluate(folder,'M1',res)
        logs[k]=records
        base=read(M2/k/'M1/dev.json')
        require(old['M1']['dev']['tape']==digest(M2/k/'M1/dev.json'),'old')
        old_pair=compare(base,records)
        results[k]=dict(info=meta,track=s,baseline=save(folder/'additional.json',old_pair),
             identical_to_nominal=old_pair['identical'],baseline_wins=old['M1']['dev']['wins'],service=service_metrics.routes(records)['counts'])
        print(k,res[0]['end'],meta['dev']['wins'],old_pair['identical'],flush=True)
    for k in TREAT:
        v=compare(logs['start'],logs[k])
        results[k].update(reference=save(LOC/k/'paired.json',v),gain=len(v['gained']),loss=len(v['lost']))
    save(LOC/'verified.json',dict(registration=seal,measures=results))
    print(name(LOC))
if __name__=='__main__':execute()
