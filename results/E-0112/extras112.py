from scope112 import *
import zipfile,ast
dest=X/'archive-sources'
def collect():
    picks=set()
    for i in [95,101,103]:
        for parent in ('historical','registered-sources'):
            for pattern in ('*.py','*/*.py'):
                picks.update((e(i)/parent).glob(pattern))
    for root in ('ppo-families','ppo-mixed-normal','ppo-mixed-low','grpo-mixed-low','grpo-mixed-normal','grpo-adaptive-distance'):
        p=e(101)/root
        picks.add(p/'config.json')
        for q in p.glob('b[0-9][0-9][0-9]*'):
            for f in ('state.pt.gz','weights.pt','plan.json','train.jsonl','train-result.json','retry.json','current-maps.json','short-maps.json','map-decisions.json'):picks.add(q/f)
    for p in (F/'data-check.json',F/'additional-donors.json',F/'queue.json',F/'native-exposure/success-registration.json',F/'greedy-retry/decisions/uniform-diagnostic.json',F/'achieved-goals/inventory-registration.json',e(96)/'replay-revision.json',e(96)/'block-revision.json',e(101)/'grpo-adaptive-distance/expansion-clarification.json'):
        picks.add(p)
    for f in ('early112.py','drive112.py','engine112.py','pools112.py','early_check112.py','preflight112.py','extras112.py'):picks.add(X/f)
    for p in (e(103)/'review-20261216/lineage.json',e(105)/'audit-20261217/chain.json'):picks.add(p)
    return sorted(p for p in picks if permitted(p) and p.is_file())
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    obj=dest/'before.zip';m={}
    with zipfile.ZipFile(obj,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in collect():
            b=p.read_bytes()
            z.writestr(name(p),b)
            m[name(p)]=dict(sha=sha(b),size=len(b))
        z.writestr('manifest.json',pack(m))
    with zipfile.ZipFile(obj) as z:
        for f,v in m.items():require(sha(z.read(f))==v['sha']==digest(D/f),f)
    print('seal',save(dest/'seal.json',dict(files=len(m),manifest=save(dest/'manifest.json',m),archive=digest(obj))),len(m))
