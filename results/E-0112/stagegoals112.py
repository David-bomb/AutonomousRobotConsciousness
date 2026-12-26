"""H-19. Prepack the known R2 goals, so W0 controls need not wait for the other W1 streams.
No change to the primary inputs. Require final byte match before accepting the comparisons.
"""
from shortgoals112 import *
import boundary112 as boundary,cross112 as xfit,shortgoals112 as nominal
EARLYGOAL=X/'goal-cut'
CODE_GOAL=[*EXTRA_CODE,Path(__file__),Path(nominal.__file__)]
def status():
    proof=read(BASE_NOM/'verified.json')
    v=proof['detail']
    require(proof['registration']==digest(BASE_NOM/'registration.json')and
            v['coverage']<v['new_coverage']==960 and v['before']['tasks']+v['new_rows']==v['after'],'R2')
    return proof
def prepare():
    spec=status()
    return paired_register(EARLYGOAL,dict(purpose='A01, A0P controls only. Prepack R2 goals and require exact match later.',
                goals=spec['raw'],proof=spec['detail'],layout=read(LAYOUT/'verified.json')['raw']),CODE_GOAL+raw_inputs())
def worker(arm):
    setup();reg,p=registered_spec(EARLYGOAL)
    opened=own_input(EARLYGOAL,arm,[*raw_inputs(),*layout_files(arm),*layout_files(arm,BASE_NOM),*peer_inputs(EARLYGOAL,['complete'])])
    layout,q=bundle(LAYOUT,arm);mats,r=bundle(BASE_NOM,arm)
    require(q['raw']==p['layout']and r['raw']==p['goals']and p['proof']==r['detail'],'input')
    goals=mats['complete'];native=native_input(layout['family']['native'])
    require(sha(pack(goals))==p['proof']['raw_extended']and
            boundary.verify_goals(mats['nominal'],goals)==mats['increment'],'preserved goals')
    maps={v['task_id']:v for vs in goals['bank'].values()for v in vs}
    require(set(maps)==set(goals['best']),'goal rows')
    h=EARLYGOAL/arm
    full=pack_bank(h,native,maps,goals['best'],True)
    require(full['tasks']==p['proof']['after'],'size')
    summary=dict(goal=full,extra=r['detail'])
    save(h/'read-set.json',sorted(opened));close(EARLYGOAL,arm,reg,summary,summary)
def inputs(arm,label):
    require(label=='A01','treatment')
    return data_files(arm,'W0')+layout_files(arm,EARLYGOAL)+fileset(EARLYGOAL/arm,'goal')
def size(arm,kind):
    require(kind=='goal','only targets')
    data,r=bundle(EARLYGOAL,arm);require(data==r['detail'],'early manifest')
    return Samples(EARLYGOAL/arm,'goal',data['goal'])
def early_contract():
    proof=status();rep=read(EARLYGOAL/'verified.json')
    require(rep['registration']==digest(EARLYGOAL/'registration.json')and proof['detail']==rep['detail']['extra'],'paired preparation')
    with patch.object(xfit,'PACKED',EARLYGOAL):xfit.contract('A01')
def closeout():
    complete=read(PACKED/'verified.json');stage=read(EARLYGOAL/'verified.json')
    require(complete['registration']==digest(PACKED/'registration.json')and
            stage['registration']==digest(EARLYGOAL/'registration.json'),'registrations')
    for k in ('extra','goal'):require(complete['detail'][k]==stage['detail'][k],k+' mismatch')
    require(complete['detail']['extra']==status()['detail'],'R2 binding')
    files={}
    for arm in 'AB':
        v={p.name:digest(p)for p in fileset(PACKED/arm,'goal')}
        w={p.name:digest(p)for p in fileset(EARLYGOAL/arm,'goal')}
        require(v==w and v['bank.json']==stage['detail']['goal']['file'],'goal bytes')
        files[arm]=v
    require(files['A']==files['B'],'paired goals')
    out=dict(complete=digest(PACKED/'verified.json'),early=digest(EARLYGOAL/'verified.json'),files=files['A'],script=digest(Path(__file__)))
    save(EARLYGOAL/'final-agreement.json',out)
    print('agreed',len(files['A']),complete['detail']['goal'],flush=True)
def main(key,who):
    if key=='verify':
        closeout();return
    if key=='pack':
        if who=='run':
            prepare();run_pair(Path(__file__),EARLYGOAL,[key])
        else:worker(who)
        return
    require(key in ('A01','A0P','R0P')and who in ('A','B','run'),'control')
    if key=='A01':
        if who=='run':
            early_contract();run_pair(Path(__file__),TX[key],[key])
        else:
            with patch.multiple(xfit,data_files=inputs,now_bank=size):xfit.fit_arm(key,who)
        return
    if key=='A0P':
        if who=='run':
            with patch.object(nominal,'require_nominal',lambda label:status()):nominal.offline_reg(key)
            run_pair(Path(__file__),TX[key],[key])
        else:nominal.offline_worker(key,who)
    if key=='R0P':
        with patch.object(online,'TREAT',NP),patch.object(online,'ON',ROOT_N/'online'):
            if who=='run':
                with patch.object(nominal,'require_nominal',lambda label:status()):nominal.online_reg('A0P')
                run_pair(Path(__file__),ROOT_N/'online/A0P',[key])
            else:online.rx('A0P',who)
if __name__=='__main__':main(*sys.argv[1:])
