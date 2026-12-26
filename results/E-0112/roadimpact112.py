"""H-20. Hold every other historical candidate fixed, drop both endpoint providers before the 134-way comparison."""
from finalstock112 import *
import stock112,refresh112
from unittest.mock import patch
ROOT_EFFECT=X/'checks/endpoint-impact'/digest(Path(__file__))[:10]
def without(spec,arm,removed,prior=None):
    real=refresh112.intake;consumer=refresh112.consume
    dropped=defaultdict(Counter)
    def intake_(best,native,attempts,tid,r,src,loc):
        if src=='online' and loc[0] in removed:
            dropped[loc[0]].update(rides=1,wins=r['success'],actions=r['steps']);return
        real(best,native,attempts,tid,r,src,loc)
    env=refresh112.prior_maps(arm)
    def consume_(spec1,arm1,best,native,counts,ignored):
        return consumer(spec1,arm,best,native,counts,prior['prefixes'] if prior else None)
    with patch.object(refresh112,'intake',intake_),patch.object(refresh112,'prior_maps',lambda _:env),patch.object(refresh112,'consume',consume_):
        base,report=refresh112.refresh(spec,'diagnostic')
    require(set(dropped)==set(removed),'skip')
    return base,report,dropped
def historical():
    cpu_only()
    names=list(refresh112.rd.program('endpoint'))
    prior=read(FIRST_STOCK)
    require(set(names)<=set(prior['prefixes']) and len(names)==2,'membership')
    source=E9_ROOT/'native/hist'
    pool=read(source/'pool.json')['best'];s=read(source/'result.json')
    require(digest(source/'pool.json')==s['pool']==read(stock_proof())['original_771'],'pool provenance')
    student=X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json')
    parents=read(student)['parents']
    require(read(stock_proof())['student']==digest(student) and len(parents)==82 and sum(parents.values())==49152,'exposures')
    proof=X/'checks/endpoint-review'/digest(X/'gatecheck112.py')[:10]/'verified.json'
    require(not read(proof)['entry'],'failed gate')
    key=pin(ROOT_EFFECT,dict(protocol='historical fixed auxiliary inputs. Remove two sources before their first intake. Keep all other routes unchanged.',
                          names=names,pre=digest(FIRST_STOCK),early=read(refresh112.inventory_proof())['original'],
                          full=read(stock_proof())['physical'],student=digest(student),probe=digest(proof)),
        [*FINAL_CODE,Path(__file__),stock_proof(),proof,student,side112.shelf()/'verified.json'])
    proposed,info,dropped=without(points(boundaries(),True),'hist',names,prior)
    require(proposed['prefixes']==prior['prefixes'],'not the same read cuts')
    first=compare_stock(trace(prior['best']),trace(proposed['best']))
    save(ROOT_EFFECT/'initial.json',dict(only=first,full=info,omitted=dropped))
    reference=legacy_source_ids()['cut']
    env=native_input(read(CASES)['native'])
    expected={a:{k:p[k] for k in ('commands','groups','prefix')} for a,p in reference.items()}
    alt,after,info=stock112.combine(points(boundaries2(),True),'hist',env,proposed,mission_files(),extra_legacy(),expected)
    best=alt['best'];diffs=compare_stock(trace(pool),trace(best))
    def winners(stock,k):
        return {t:[v['locator'],parents.get(t,0)] for t,v in stock.items()if v.get('source')=='online' and v['locator'][0]==k}
    influence={k:dict(first=winners(prior['best'],k),final=winners(pool,k))for k in names}
    require(not diffs['new'] and set(diffs['gone']+diffs['changed'])<=set.union(*(set(q['final'])for q in influence.values())),'unexplained')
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
    stats=dict(removed=dropped,from_pool=len(pool),to_pool=len(best),overlap=diffs,counts=Counter(v['reason'] for v in result.values()),samples=batches)
    save(ROOT_EFFECT/'verified.json',dict(usage=influence,registration=key,ablation=stats,details=result))
    print(name(ROOT_EFFECT),[(k,len(v['first']),len(v['final']))for k,v in influence.items()],stats['counts'],batches,flush=True)
if __name__=='__main__':historical()
