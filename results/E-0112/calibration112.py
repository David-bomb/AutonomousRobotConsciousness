from retry112 import *
def main():
    setup()
    root=X/'checks/calibration'/digest(Path(__file__))[:10]
    family=read(F/'family-frontier/train.json');ids=read(X/'checks/training-ids.json')['retry']
    rows=rows_of(family)
    for band,t in ids:require(next(v for v in family[band] if v['task_id']==t)==rows[t],'duplicate')
    old=read(F/'greedy-retry/candidates.json')['labels']
    with torch.inference_mode():new=calibrate(archival('B12'),rows,ids,root)
    diff=Counter();rides=actions=0
    for i in range(45):
        before=read(F/'greedy-retry/calibration'/f'batch-{i:02d}.json')
        after=json.loads(zlib.decompress((root/f'batch-{i:02d}.z').read_bytes()))
        for x,y in zip(before,after,strict=True):
            require(x.keys()==y.keys(),'coverage')
            for k,r in x.items():
                if k not in ('greedy','0.25','0.5'):require(r==y[k],'metadata');continue
                for u,v in zip(([r] if k=='greedy' else r),([y[k]] if k=='greedy' else y[k]),strict=True):
                    require(u['commands']==v['commands'] and u['status']==v['status'],'changed replay')
                    rides+=1;actions+=u['steps']
                    diff.update([t for t in u if u[t]!=v.get(t)])
    require(old==new and list(old)==list(new),'calibration')
    report=dict(counts=dict(Counter(new.values())),rides=rides,actions=actions,diff=dict(diff),code=seal_code(RETRY_CODE))
    save(root/'verified.json',report)
    print({k:v for k,v in report.items() if k!='code'})
if __name__=='__main__':main()
