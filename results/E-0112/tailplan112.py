"""Pin decision rules only. No archived feature rows, learned shifts or trajectories passed to workers."""
from forkpanel112 import *
TAIL=X/'late-plan/tail'
REGS=dict(T46='turn-start45',A47='azimuth46',S47='sweep47',W48='wake48',N49='turntune48')
TAIL_CODE=FOR_FILES+[Path(__file__),TRACE/'late110.py',TRACE/'fit110.py',act.T111/'train111.py',*[F/(k+'.py') for k in (
    'service_start_units','service_turn_start_train','service_azimuth46','service_radial47','service_symmetry47','service_wake48','service_turntune48')]]
def tail_inputs():return [TAIL/'settings.json',TAIL/'verified.json']
def late_config():
    require(read(TAIL/'verified.json')['settings']==digest(TAIL/'settings.json'),'late settings')
    return read(TAIL/'settings.json')
def rules():
    sources={k:F/p/'registration.json' for k,p in REGS.items()}
    plan={}
    for k,p in sources.items():
        v=read(p)
        plan[k]={field:v[field] for field in ('columns','lr','terms','arms','rates','groups','units','seed','batch') if field in v}
        require(plan[k]['seed']==schedule()[k]['seed'],'settings seed')
        if k!='W48':require(plan[k]['lr']==read(history_config(k))['data']['lr'],'settings LR')
    w=checked_index()['W48'].parent/'config.json'
    chosen=read(w)['synthesis']
    require([(r['unit'],r['j'],r['rate']) for r in chosen]==[(r['unit'],r['j'],r['rate'])for r in read(history_config('W48'))['data']['choices']],'static roles')
    t=plan['T46'];wcfg=plan['W48']
    require(wcfg['units']==t['units'] and [t['units'][c['j']] for c in chosen]==plan['N49']['units'] and len(chosen)==7,'W48 slots')
    require([u['unit'] for u in chosen]==plan['N49']['units'] and all(u['rate'] in wcfg['rates'] for u in chosen),'roles')
    require(t['arms']['rotate']==4 and t['batch']==96 and t['lr']==.001,'T46')
    wcfg['roles']=[dict(j=c['j'],rate=c['rate']) for c in chosen]
    plan['protocol']=dict(T46='first 16 silent units in ascending order on R45 train and eight transformed starts. Record later activation separately. Stop before training if fewer than 16.',
       W48='fixed historical slot and target rates, new quantile from own R48. No old shift. Stop on activation at later R48 views.',
       N49='primary full-native R48 trajectories. W48 decisions compared before update, then secondary W48 trajectories control only.',
       S47='rescue only: ignore all alternatives on baseline winners. Keep terminal reward only there.')
    reg=pin(TAIL,dict(stages=list(REGS),archive=digest(A/'seal.json'),rule='static specs only, same pre-registered winning arms'),TAIL_CODE+[*sources.values(),w,*plan_input()])
    h=save(TAIL/'settings.json',plan)
    save(TAIL/'verified.json',dict(registration=reg,settings=h))
    print(name(TAIL),h,wcfg['roles'],flush=True)
def slots(units):
    return [units[c['j']] for c in late_config()['W48']['roles']]
if __name__=='__main__':rules()
