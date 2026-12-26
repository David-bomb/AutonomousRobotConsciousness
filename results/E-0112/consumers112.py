"""H-19. Only consumers proven to require 960 quartets may read supplemental ones.
Decision probes use only the original tape and its own eligible goal set.
MC labels require four observations per native map, not all late commands.
"""
from boundary112 import *
import drive_roads112 as rd, returns112 as mc
CODE_READ=CODE_APPLY+rd.ROAD_CODE+mc.MC_CODE+[Path(rd.__file__),Path(__file__)]
def corpus():
    proof=read(PATH_COV/'verified.json')
    require(proof['required_supplement'] and proof['registration']==digest(PATH_COV/'registration.json'),'not a nominal deficit')
    x=read(BASE_NOM/'verified.json')
    require(x['registration']==digest(BASE_NOM/'registration.json') and
            x['detail']['coverage']==proof['actual']['count']<x['detail']['new_coverage']==960,'corpus')
    return x
def register(stage):
    x=corpus()
    plan=dict(kind=stage,layout=read(LAYOUT/'verified.json')['raw'],source=x['raw'],r2=rd.pair_input(rd.r2_origin()),
               covered=x['detail']['coverage'],protocol='conditional on H-19, retain immutable original-budget failure')
    if stage=='decision':
        v=[early_source(arm)[0]for arm in 'AB']
        require(v[0]==v[1],'teacher')
        plan.update(teacher=v[0],rule='only eligible nominal goals and source tape, 6 pilot per family, at most 18 in training',
                    seed=103222,widths=[6,18],repeats=4,
                    gate_control=read(X/'checks/roads-gates/decision'/digest(X/'roads112.py')[:10]/'verified.json'))
        dst=rd.ROAD/'decision-bank'
    elif stage=='mc':
        hist=X/'checks/mc'/digest(X/'returns112.py')[:10]/'verified.json'
        plan.update(rule='original MC requires 3840 native rides. Use first quartet at every start only. No replacement of nominal examples.',
                   scheme='4 original attempts per start, no truncated goals, discount .99, 12 states per run at most',
                   additional=read(EXTRA_H19/'verified.json')['raw'],hist=digest(hist))
        dst=mc.MC
    else:raise ValueError(stage)
    paired_register(dst,plan,CODE_READ+raw_inputs())
    return dst
def fresh(stage,arm):
    setup()
    decision=stage=='decision'
    dst=rd.ROAD/'decision-bank' if decision else mc.MC
    reg,p=registered_spec(dst)
    allowed=parent_files(X/'early',arm,'B12') if decision else extra_files(arm)
    opened=own_input(dst,arm,[*allowed,*raw_inputs(),*layout_files(arm),*layout_files(arm,BASE_NOM),
                      *rd.packed_parent(rd.r2_origin(),arm),*peer_inputs(dst,['complete'])])
    maps,v=bundle(LAYOUT,arm);material,stamp=bundle(BASE_NOM,arm)
    m,_,before,_=rd.source_receipt(rd.r2_origin(),arm)
    require(p['source']==stamp['raw'] and p['layout']==v['raw'] and receipt(m)==p['r2'],'nominal parent')
    prior=material['nominal']
    family=maps['family'];native=native_input(family['native'])
    initial=exposure([json.loads(l)for l in before.splitlines()],native)
    require(prior['first']==initial['first'] and p['covered']==initial['count'],'quarter identities')
    if decision:
        parent,state=early_source(arm)
        require(p['teacher']==parent,'teacher')
        prereq=rd.choice_set(family,prior,before,6)
        items=rd.choice_set(family,prior,before,18)
        families=Counter(r['family'] for r,c in prereq)
        save(dst/arm/'candidate-count.json',dict(pilot=families,training=Counter(r['family']for r,c in items)))
        require(len(families)==10 and set(families.values())=={12} and len(prereq)==120,'failed original pilot support')
        require(len({c['id']for _,c in items})==len(items) and all(c['parent'] in prior['first']for _,c in items),'nominal eligibility')
        stats,pilot=rd.decision_gate(rd.mknet(state['net']),prereq)
        comparison=rd.choices112.split_choices(pilot)
        require(stats['gate']==comparison['combined'],'gate check')
        stats.update(split=comparison['groups'],native_only=comparison['native_only'],no_native_loss=comparison['no_native_loss'],
                    cases=len(items),nominal=True,pilot_families=families)
        add=dict(cases=[c for _,c in items],rows={c['id']:row for row,c in items},pilot=pilot,split=comparison)
    else:
        verified,stream=full_data(arm)
        require(stream.startswith(before) and bundle(EXTRA_H19,arm)[1]['raw']==p['additional'],'extended source')
        complete=material['complete']
        require(verify_goals(prior,complete)==material['increment'],'missing attribution')
        try:mc.q4(map(json.loads,before.splitlines()),native,prior)
        except (RuntimeError,ValueError,AssertionError) as err:
            require('quartets' in str(err),'not a coverage failure')
            save(dst/arm/'refusal.json',dict(error=str(err),have=p['covered'],missing=prior['unseen'],groups=len(before.splitlines())))
        else:raise AssertionError('supplement not justified')
        groups=mc.q4(map(json.loads,stream.splitlines()),native,complete)
        confirm={g['task']:g for g in map(json.loads,before.splitlines()) if g['task'] in prior['first'] and prior['first'][g['task']]==g['group']}
        require(len(confirm)==p['covered'] and all(groups[k]==v for k,v in confirm.items()),'replace native')
        require(set(groups)-set(confirm)==set(prior['unseen']),'extra')
        add=mc.generate_mc(dst/arm,native,complete,groups,False)
        stats=dict(counts=add['counts'],groups_used=len(groups),original=len(confirm),extra=960-len(confirm),
                   added_rides=4*(960-len(confirm)),raw_quartets=sha(pack(groups)))
    save(dst/arm/'read-set.json',sorted(opened))
    close(dst,arm,reg,add,stats)
    if decision:require(stats['gate'],'document failed pilot')
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    if mode=='run':run_pair(Path(__file__),register(phase),[phase])
    else:fresh(phase,mode)
