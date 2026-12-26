"""H-19. Count all 84 *nominal* prefixes before deciding if W28 lacks any starts.
If so, an opt-in controlled supplement selects exactly the first quartet of missing IDs only.
"""
from boundary112 import *
import collections
NATIVE_CUT=X/'native-cut'
C_CODE=CODE_APPLY+[Path(__file__),F/'native_success_inventory.py',F/'native_exposure.py']
def sign_cut():
    cfg=procedure()
    basis={a:read(origin(a)/'verified.json')['outputs'][a][-1]for a,n in cfg['order']}
    require(len(basis)==84 and all(basis[a]['stage']==tag(a,n)for a,n in cfg['order']),'84 exact cuts')
    spec=dict(primary=False,rule='Eligibility of 84-source bank. No supplementary tape, no transferred wins.',
              layout=read(LAYOUT/'verified.json')['raw'],protocol=cfg,conditions=basis,
              goals=read(BASE_NOM/'verified.json')['raw'])
    return paired_register(NATIVE_CUT,spec,C_CODE+raw_inputs())
def actual_cut(arm):
    setup();reg,p=registered_spec(NATIVE_CUT)
    files=[*raw_inputs(),*layout_files(arm),*layout_files(arm,BASE_NOM),*peer_inputs(NATIVE_CUT,['complete'])]
    for a,n in p['protocol']['order']:files.extend(parent_files(origin(a),arm,tag(a,n)))
    opened=own_input(NATIVE_CUT,arm,files)
    layout,q=bundle(LAYOUT,arm);mats,r=bundle(BASE_NOM,arm)
    require(p['goals']==r['raw'] and p['layout']==q['raw'],'input')
    native=native_input(layout['family']['native'])
    counts=Counter()
    def reader(a,n):
        meta,state,raw,info=verified_end(origin(a),arm,a,n)
        require(meta['semantic']==p['conditions'][a]['key'],'source')
        rows=[json.loads(row) for row in raw.splitlines()]
        counts.update(g['task']for g in rows if g['task'] in native)
        return rows,meta['semantic']
    source=assemble(native,p['protocol'],reader)
    require(sha(pack(source['goals']))==r['detail']['raw_nominal'] and sha(pack(source['goals']))==sha(pack(mats['nominal'])),'nominal verification')
    require(verify_goals(source['goals'],mats['complete'])==mats['increment'],'goal reference')
    require(sorted(counts)==source['seen'] and set(native)-set(counts)==set(source['unseen']),'counts')
    n=len(counts)
    report=dict(visited=n,full=n==960,missing=source['unseen'],successes=len(source['native']),by_source=source['counts'],
                threshold='original inventory requires attempts on all 960 native maps',groups=sum(counts.values()))
    dest=NATIVE_CUT/arm
    if n<960:
        save(dest/'refusal.json',report)
        report['before']=pack_bank(dest,native,native,source['native'],False)
    save(dest/'reads.json',sorted(opened))
    close(NATIVE_CUT,arm,reg,dict(source=source,frequency=counts),report)
def sign_repair():
    check=read(NATIVE_CUT/'verified.json')
    require(check['registration']==digest(NATIVE_CUT/'registration.json') and
            check['detail']['visited']<960 and check['detail']['missing'],'supplement only on measured failure')
    cfg=procedure()
    spec=dict(primary=False,amendment='H-19B. W28 adds exactly one first quartet per absent native ID, no other expanded W28 input. A26 all first quartets.',
              protocol=cfg,layout=read(LAYOUT/'verified.json')['raw'],goals=read(BASE_NOM/'verified.json')['raw'],
              extra=read(EXTRA_H19/'verified.json')['raw'],conditions=read(NATIVE_CUT/'registration.json')['spec']['conditions'],
              source=check['raw'],before=check['detail']['before'],which=check['detail']['missing'])
    return paired_register(PACKED,spec,C_CODE+raw_inputs())
def supplement(native,source,tape,extended):
    missing=set(source['unseen'])
    require(missing and missing<=set(source['goals']['unseen']),'not a valid coverage gap')
    ids={t:extended['first'][t]for t in missing}
    base=source['counts'][R2]
    selected={}
    rows=[]
    for i,line in enumerate(tape.splitlines(),1):
        g=json.loads(line)
        require(g['group']==i,'gap')
        if g['task'] in ids and i==ids[g['task']]:
            require(i>base['groups'] and len(g['rides'])==4 and g['task'] not in selected,'duplicate')
            for r in g['rides']:
                live=course.CourseRide(native[g['task']])
                for j,a in enumerate(r['commands'],1):
                    require(live.step(int(a))[1]==(j==r['steps']),'ride length')
                require(live.record()==r,'physical')
            selected[g['task']]=dict(group=i,commands=g['commands'],steps=sum(r['steps']for r in g['rides']),wins=g['wins'],sha=sha(line))
            rows.append(g)
        else:rows.append({'task':None,'group':i})
    require(selected.keys()==missing,'missing')
    chosen=history112.fns()['native_choices'](native,(R2,rows))
    require(chosen.keys()<=missing and not chosen.keys()&source['native'].keys(),'new only')
    return chosen,dict(missing=sorted(missing),selected=selected,added=sorted(chosen),extra_wins=sum(m['wins'] for m in selected.values()),
           extra_rides=4*len(selected),cost_selected=sum(m['steps']for m in selected.values()))
def repair(arm):
    setup();reg,p=registered_spec(PACKED)
    opened=own_input(PACKED,arm,[*raw_inputs(),*layout_files(arm),*layout_files(arm,BASE_NOM),*layout_files(arm,NATIVE_CUT),
                      *extra_files(arm),*peer_inputs(PACKED,['complete'])])
    layout,q=bundle(LAYOUT,arm);mats,r=bundle(BASE_NOM,arm)
    payload,z=bundle(NATIVE_CUT,arm);source=payload['source'];extra,tape=full_data(arm)
    require(q['raw']==p['layout'] and r['raw']==p['goals'] and z['raw']==p['source'] and
            source['unseen']==p['which'] and bundle(EXTRA_H19,arm)[1]['raw']==p['extra'],'donors')
    require(sha(pack(source['goals']))==r['detail']['raw_nominal'] and
            verify_goals(source['goals'],mats['complete'])==mats['increment'],'goals')
    native=native_input(layout['family']['native'])
    add,audit=supplement(native,source,tape,mats['complete'])
    audit['nominal']=p['before'];audit['extra_training_commands']=extra['source']['cost']
    source['supplement']=audit;source['native'].update(add)
    source['seen']=sorted(set(source['seen'])|set(source['unseen']));source['unseen']=[]
    source['branches']=dict(Counter(r['source_branch']for r in source['native'].values()))
    source['goals']=mats['complete']
    dest=PACKED/arm
    result=make(dest,native,source)
    result.update(amendment='H-19',extra=r['detail'],native_extra=audit)
    if not add:require(result['native']==p['before'],'unchanged winning examples')
    save(dest/'read-set.json',sorted(opened))
    close(PACKED,arm,reg,result,result)
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    if phase=='check':root=NATIVE_CUT;plan=sign_cut;work=actual_cut
    elif phase=='supplement':root=PACKED;plan=sign_repair;work=repair
    else:raise ValueError(phase)
    if mode=='run':plan();run_pair(Path(__file__),root,[phase])
    else:work(mode)
