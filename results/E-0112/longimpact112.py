"""Trace only the two equal long configurations to the selected S38 training rows. No assumption of equal rewards downstream."""
from finalstock112 import *
import matchedpair112 as twins,stock112,refresh112
from unittest.mock import patch
ROOT_EFFECT=X/'checks/long-impact'/digest(Path(__file__))[:10]
def evaluate():
    cpu_only();history=read(twins.ROOTPAIR/'historical.json')
    names=history['order'];source=E9_ROOT/'native/hist'
    pool=read(source/'pool.json')['best'];s=read(source/'result.json')
    require(digest(source/'pool.json')==s['pool']==read(stock_proof())['original_771'],'pool provenance')
    student=X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json')
    parents=read(student)['parents']
    require(read(stock_proof())['student']==digest(student) and len(parents)==82 and sum(parents.values())==49152,'exposures')
    prior=read(FIRST_STOCK)
    require(not (set(names)&set(prior['prefixes'])),'earlier affected')
    candidates={k:{t:item['locator'] for t,item in pool.items() if isinstance(item.get('locator'),list) and item['locator'][0]==k} for k in names}
    influence={}
    for k,v in candidates.items():
        seen={t:dict(index=loc,samples=parents.get(t,0),link=s['links'].get(t)) for t,loc in v.items()}
        for z in seen.values():
            if z['samples']:require(z['index'][1]>=history['difference']['first']['action']['group'],'timing')
        influence[k]=dict(tasks=seen,winners=len(v),used=len(set(v)&set(parents)),draws=sum(r['samples'] for r in seen.values()))
    spec=dict(scope='Do not regenerate dependent training. Drop both sources in a diagnostic on a fixed teacher and original auxiliary panels.',
              history=history['registration'],reference=read(stock_proof())['physical'],student=digest(student),sources=names)
    pin(ROOT_EFFECT,spec,[*FINAL_CODE,Path(__file__),stock_proof(),twins.ROOTPAIR/'historical.json',student,side112.shelf()/'verified.json'])
    save(ROOT_EFFECT/'receipt.json',dict(inputs=influence,original=sha(pack(pool)),students=digest(student)))
    plus=boundaries2();reference=legacy_source_ids()['cut']
    env=native_input(read(CASES)['native'])
    expected={a:{k:p[k] for k in ('commands','groups','prefix')} for a,p in reference.items()}
    captured=Counter();real=refresh112.intake
    def remove(best,native,attempts,tid,r,src,loc):
        if src=='online' and loc[0] in names:
            captured[loc[0]]+=1;return
        real(best,native,attempts,tid,r,src,loc)
    with patch.object(refresh112,'intake',remove):
        alt,after,info=stock112.combine(points(plus,True),'hist',env,prior,mission_files(),extra_legacy(),expected)
    require(set(captured)==set(names),'removal')
    best=alt['best'];diffs=compare_stock(trace(pool),trace(best))
    require(not diffs['new'] and set(diffs['gone']+diffs['changed'])<=set.union(*(set(q)for q in candidates.values())),'unexplained')
    _,ref,_,_,ctx,_,_=side112.prepare_side('hist')
    ctx.update(which='ablate',root=ROOT_EFFECT,pool=best)
    def map_source(f,sha_):
        if f.parent.name=='tasks' and f.parent.parent.name=='ablate':f=CONTROL/'second/hist/tasks'/f.name
        require(sha_==digest(f),'certificate')
        return f
    ctx['filesame']=map_source
    result={};batches=Counter()
    for t in sorted(diffs['gone']+diffs['changed']):
        old=read(ref/'tasks'/(t+'.json'))
        if t not in best:reason='missing'
        else:
            ctx['process'](t);new=read(ROOT_EFFECT/'tasks'/(t+'.json'))
            if new.get('withheld'):reason='unknown-geometry'
            elif 'file' in old and 'file' in new:reason='same-labels' if old['file']==new['file'] else 'different-labels'
            elif 'file' in old:reason='excluded'
            elif 'file' in new:reason='newly-admitted'
            else:reason='neither'
        result[t]=dict(reason=reason,draws=parents.get(t,0),selected=t in parents)
        batches[reason]+=parents.get(t,0)
    stats=dict(removed=captured,from_pool=len(pool),to_pool=len(best),overlap=diffs,counts=Counter(v['reason'] for v in result.values()),samples=batches)
    save(ROOT_EFFECT/'verified.json',dict(usage=influence,registration=digest(ROOT_EFFECT/'registration.json'),ablation=stats,details=result))
    print(name(ROOT_EFFECT),[(k,v['winners'],v['used'],v['draws']) for k,v in influence.items()],stats['counts'],batches,flush=True)
if __name__=='__main__':evaluate()
