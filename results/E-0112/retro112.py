"""VH-01. Map-by-map audit of frozen E-0018 command logs from 32 named ancestors.
No action selection. A campaign ID such as X23 is never interpreted as an observed score.
"""
from scope112 import *
import collections
import behavior112 as beh,chainbook112 as chain,devpairs112 as pairs,devproof112 as validator
HERE=Path(__file__);BASE=X/'checks/historical-pairs'/digest(HERE)[:10]
def metrics(rows,games):
    count=collections.Counter();cost=0.;by=collections.Counter()
    for r in rows:
        k=r['name'];g=games[k]
        stats=validator.rules.audit(g,r,(g.direct,g.real));count.update(stats)
        cost+=r['actual_return'];by[g.skill]+=int(r['success'])
    require(len(rows)==100 and {r['name'] for r in rows}==set(games),'panel')
    return dict(observed=count,total_return=cost,by_skill=by)
def analyse(k,frozen,actors,maps,compare):
    v=chain.PROG[k];file=D/v['path'];p=file.parent/'dev/rides.json'
    require(p.is_relative_to(F)and permitted(p) and digest(file)==frozen[name(file)]['sha256']==v['weight'],'weight')
    require(digest(p)==frozen[name(p)]['sha256']==v['dev']['tape'],'old dev')
    old=read(p);old_w=chain.loader.torch.load(file,map_location='cpu',weights_only=True)['state']
    h=chain.loader.initial_weights(old_w)
    home,tag,sig,new=beh.observed(k)
    a=metrics(old,maps);b=metrics(new,maps)
    require(a['observed']['success']==v['dev']['success'] and a['observed']['steps']==v['dev']['steps'],'archived counts')
    require(b['observed']['success']==sig['wins'] and b['observed']['steps']==sig['steps'] and b['observed']['bumps']==sig['bumps'],'new counts')
    pair=compare(old,new)
    def attrs(row):return {t:row[t] for t in ('commands','actual_return','steps','status','success','services','bumps','refuels','repairs')}
    byid={u['id']:u for u in pair['maps']}
    for r in old:byid[r['name']]['former']=attrs(r)
    for r in new:byid[r['name']]['rebuilt']=attrs(r)
    for u in pair['maps']:
        if u['first']is None:require(u['former']==u['rebuilt'],'physical conflict')
    if k in actors:
        t=actors[k];require(t['weights']==sig['weights'] and t['home']==home and t['historical_weight_file']==v['weight'],'chain')
        require(not tag or t['tag']==tag,'boundary')
        if k not in beh.LATE:require(t['key']==read(X/home/'sync/A'/(tag+'.json'))['key'],'checkpoint')
    evidence=dict(check=digest(HERE),reading=digest(Path(beh.__file__)),comparator=digest(X/'online112.py'),
        historical=dict(weights=digest(file),tensors=h,source=name(p),tape=digest(p),summary=a,parent=v['parent']),
        current=dict(weights=sig['weights'],root=home,source=name(X/home/'A'/tag/'dev.json'),receipt=digest(X/home/'verified.json'),tape=sig['tape'],summary=b),
        pair=pair,scope='One dev panel, historical logs and two matching new logs. Measures the total difference across ancestry, not an isolated intervention.')
    result=save(BASE/'points'/(k+'.json'),evidence)
    data=dict(evidence=result,scores=[a['observed']['success'],b['observed']['success']],same_tensor_hash=h==sig['weights'],
        retained=pair['common'],gained=len(pair['gained']),lost=len(pair['lost']),identical=pair['identical'],
        first_action_changed=sum(r['first']==1 for r in pair['maps']),detours=[v['by_skill']['detour']for v in [a,b]])
    print(k,data['scores'],data['retained'],data['gained'],data['lost'],data['identical'],data['detours'],flush=True)
    return data
def run(level):
    n={'X23':'H33','X32':'X32','S38':'S38','M1':'M1'}[level]
    proof=chain.OUT/(n+'.json');z=read(proof)
    require(z['through']==n and z['script']==digest(Path(chain.__file__)) and z['historical']==digest(X/'dependencies.json'),'ledger')
    keys=chain.PLAN[:chain.PLAN.index(level)+1]
    require(set(keys)-set(z['actors'])==({'X23'}if level=='X23'else set()),'wrong generations')
    require(digest(A/'manifest.json')==read(A/'seal.json')['manifest'],'archive manifest')
    frozen=read(A/'manifest.json')['files'];arena=validator.panel();method=pairs.compare_fn(arena)
    table={k:analyse(k,frozen,z['actors'],arena,method)for k in keys}
    save(BASE/(level+'.json'),dict(chain=digest(proof),panel=digest(validator.OUT/'panel.json'),
        results=table,limit='When through=X23, X23 is checked from direct A/B certificates. Its full chain is verified after X32.'))
    print(name(BASE),len(table))
if __name__=='__main__':chain.loader.torch.set_num_threads(1);run(sys.argv[1])
