"""H-19. Separate nominal cut from minimal full coverage. Keep the 84 native producer budgets unchanged."""
from coverage112 import *
import replay112
BASE_NOM=X/'nominal-goals'
CODE_APPLY=CODE_COV+[Path(__file__)]
def goals_from(how,native,stream):
    ns=history112.fns()
    def only_cfg(path):
        require(path==F/'achieved-goals/inventory-registration.json','goal provenance')
        return how['goals']
    ns['read']=only_cfg
    return ns['achieved'](native,[json.loads(row) for row in stream.splitlines()],course)
def verify_goals(src,complete):
    require(src['covered']<complete['covered']==960,'completeness')
    require(all(v==complete['first'][k] for k,v in src['first'].items()),'first group changed')
    require(all(v==complete['best'][k]for k,v in src['best'].items()),'nominal outcome changed')
    require(all(v==complete['sources'][k]for k,v in src['sources'].items()),'changed attribution')
    table=lambda x:{r['task_id']:r for u in x['bank'].values()for r in u}
    a,b=table(src),table(complete)
    require(a.keys()==src['best'].keys() and b.keys()==complete['best'].keys() and all(v==b[k] for k,v in a.items()),'rows changed')
    new=sorted(set(b)-set(a));parents=sorted({complete['best'][k]['parent']for k in new})
    require(set(parents)<=set(src['unseen']),'extra goal on nominal map')
    return dict(n_before=len(a),after=len(b),added=len(new),parents=parents,kept=len(a),unseen=src['unseen'])
def nom_reg():
    proof=read(PATH_COV/'verified.json')
    require(proof['required_supplement'] and proof['registration']==digest(PATH_COV/'registration.json'),'no deficit')
    info=read(EXTRA_H19/'verified.json')
    require(info['detail']['prior']==proof['source']['key'],'origin')
    cfg=procedure()
    require(cfg['goals']['source']==R2 and dict(cfg['order'])[R2]==LAST,'source cutoff')
    return paired_register(BASE_NOM,dict(primary=False,rule='record both goal sets, strict coverage not achieved at nominal cutoff. No training.',
                        base=proof['source'],extended=info['raw'],config=cfg,layout=read(LAYOUT/'verified.json')['raw']),CODE_APPLY+raw_inputs())
def nom_work(arm):
    setup();reg,p=registered_spec(BASE_NOM)
    inputs=[*raw_inputs(),*layout_files(arm),*parent_files(HEAD,arm,tag(R2,LAST)),*extra_files(arm),*peer_inputs(BASE_NOM,['complete'])]
    opened=own_input(BASE_NOM,arm,inputs)
    layout,q=bundle(LAYOUT,arm)
    require(q['raw']==p['layout'],'maps')
    native=native_input(layout['family']['native'])
    old=verified_end(HEAD,arm,R2,LAST)
    require(receipt(old[0])==p['base'],'prefix')
    extra,tape=full_data(arm)
    require(bundle(EXTRA_H19,arm)[1]['raw']==p['extended'] and tape.startswith(old[2]),'suffix')
    first=goals_from(p['config'],native,old[2])
    second=goals_from(p['config'],native,tape)
    diff=verify_goals(first,second)
    d=BASE_NOM/arm
    maps={r['task_id']:r for v in first['bank'].values() for r in v}
    original=pack_bank(d,native,maps,first['best'],True)
    result=dict(nominal=first,complete=second,increment=diff)
    details=dict(before=original,coverage=first['covered'],new_coverage=second['covered'],after=diff['after'],new_rows=diff['added'],
                 extra_parents=len(diff['parents']),source=extra['source'],raw_nominal=sha(pack(first)),raw_extended=sha(pack(second)))
    save(d/'reads.json',sorted(opened))
    close(BASE_NOM,arm,reg,result,details)
def pack_reg():
    # Keep the frozen W28 boundary exactly intact; fail explicitly if even the union is incomplete.
    cfg=procedure();d=read(BASE_NOM/'verified.json')
    basis={a:read(origin(a)/'verified.json')['outputs'][a][-1]for a,n in cfg['order']}
    require(d['detail']['coverage']<960 and d['detail']['new_coverage']==960,'coverage')
    spec=dict(primary=False,amendment='H-19. W28 unchanged, A26 supplement only for previously missing first quartets. Original cutoff diagnostic in nominal-goals.',
              goals=d['raw'],protocol=cfg,conditions=basis,layout=read(LAYOUT/'verified.json')['raw'])
    return paired_register(PACKED,spec,CODE_APPLY+raw_inputs())
def pack_work(arm):
    setup();reg,p=registered_spec(PACKED)
    files=[*raw_inputs(),*layout_files(arm),*layout_files(arm,BASE_NOM),*peer_inputs(PACKED,['complete'])]
    for a,n in p['protocol']['order']:files.extend(parent_files(origin(a),arm,tag(a,n)))
    opened=own_input(PACKED,arm,files)
    layout,q=bundle(LAYOUT,arm);mats,r=bundle(BASE_NOM,arm)
    require(p['goals']==r['raw'] and p['layout']==q['raw'],'input')
    native=native_input(layout['family']['native'])
    def reader(a,n):
        meta,state,raw,info=verified_end(origin(a),arm,a,n)
        require(meta['semantic']==p['conditions'][a]['key'],'source')
        return [json.loads(row)for row in raw.splitlines()],meta['semantic']
    source=assemble(native,p['protocol'],reader)
    require(sha(pack(source['goals']))==r['detail']['raw_nominal'] and source['goals']==mats['nominal'],'nominal verification')
    extra=verify_goals(source['goals'],mats['complete'])
    require(extra==mats['increment'],'missing references')
    source['goals']=mats['complete']
    dest=PACKED/arm
    result=make(dest,native,source)
    result.update(amendment='H-19',extra=r['detail'])
    save(dest/'read-set.json',sorted(opened))
    close(PACKED,arm,reg,result,result)
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    if phase=='nominal':root=BASE_NOM;register_own=nom_reg;work_on=nom_work
    elif phase=='pack':root=PACKED;register_own=pack_reg;work_on=pack_work
    else:raise ValueError(phase)
    if mode=='run':register_own();run_pair(Path(__file__),root,[phase])
    else:work_on(mode)
