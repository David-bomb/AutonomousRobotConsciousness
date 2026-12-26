"""H-19. Effect of using only the achieved goals present at the nominal threshold.
Both native conditions keep their exact W8192 state and reset nothing until R34.
"""
from transfer112 import *
import cross112 as train,transfer112 as online
from boundary112 import BASE_NOM,CODE_APPLY
from unittest.mock import patch
ROOT_N=X/'nominal-effect'
NP=['A1P','A0P']
TX.update({k:ROOT_N/'offline'/k for k in NP})
EXTRA_CODE=[*ACTIVE_CODE,*CODE_APPLY,Path(__file__)]
def require_nominal(label):
    require(label in NP,'diagnostic only')
    p=read(BASE_NOM/'verified.json')
    require(p['registration']==digest(BASE_NOM/'registration.json') and
            0<p['detail']['coverage']<p['detail']['new_coverage']==960 and
            p['detail']['before']['tasks']+p['detail']['new_rows']==p['detail']['after'],'nominal gate')
    companion=read(PACKED/'verified.json')
    require(companion['detail']['amendment']=='H-19' and companion['detail']['extra']==p['detail'],'basis')
    return p
def offline_reg(label):
    p=require_nominal(label);donor=w_parent(label)
    ancestor=pair_input(donor)
    banks=dict(goal=p['detail']['before'])
    banks['native']=read(PACKED/'verified.json')['detail']['native'] if label[1]=='1' else read(OLD/'verified.json')['native']
    require(banks['native']['original_check']==(label[1]=='0') and not banks['goal']['original_check'],'source')
    return paired_register(TX[label],dict(label=label,primary=False,study='H-19 nominal coverage, W state unchanged',
                   parent=ancestor['key'],weights=ancestor['weights'],state=ancestor['parts'],banks=banks,
                   before=p['raw'],coverage=p['detail']['coverage'],seed=95002,sites=A_BUDGET,dev=A_BUDGET,
                   rate=.0001,T=.25,grad_clip=1.,loss='weighted terminal reward x CE',batch=96,
                   transfer='matching net/Adam/PCG/torch at W8192'),EXTRA_CODE+raw_inputs())
def nom_files(arm,label):
    return [*data_files(arm,'W'+label[1]),*layout_files(arm,BASE_NOM),*fileset(BASE_NOM/arm,'goal')]
def nom_bank(arm,kind):
    if kind=='native':return now_bank(arm,kind)
    require(kind=='goal','unknown')
    z,m=bundle(BASE_NOM,arm)
    require(m['detail']['raw_nominal']==sha(pack(z['nominal'])) and z['nominal']['covered']==m['detail']['coverage'],'corpus')
    return Samples(BASE_NOM/arm,kind,m['detail']['before'])
def offline_worker(label,arm):
    with patch.multiple(train,data_files=nom_files,now_bank=nom_bank):fit_arm(label,arm)
def online_reg(label):
    p=require_nominal(label)
    cfg=[c for c in src(R34) if c['budget']<=65536]
    require(cfg and cfg[-1]['budget']==65536,'cutoff')
    ancestor=pair_input(rx_parent(label))
    return paired_register(ROOT_N/'online'/label,dict(label=label,primary=False,study='H-19 nominal at R34',ancestor=ancestor,
                   name=R34,budgets=cfg,input_type='A24576 weights only; fresh Adam',
                   layout=read(LAYOUT/'verified.json')['raw'],measure=[65536],coverage=p['detail']['coverage']),
                   EXTRA_CODE+raw_inputs()+[X/'resolved.json'])
def tables():
    report={}
    for prefix in ('A1','A0'):
        for stage,n in [('offline',k) for k in A_BUDGET]+[('online',65536)]:
            data=[];receipt_={}
            for suffix in 'P10':
                label=prefix+suffix
                if stage=='offline':
                    path=TX[label];t=tagfit(label,n)
                    m,st,tape,stats=fetch(path,'A',t,'updates',n)
                    point=read(path/'verified.json')['records'][t]
                    require(m['semantic']==point['key'],'key')
                    end=dict(count=m['end'],nonzero=stats['nonzero'],loss=stats['loss'],draw_hash=stats['draw_hash'])
                    initial=read(path/'registration.json')['spec']['parent']
                else:
                    path=(ROOT_N/'online' if suffix=='P' else ON)/label;t=tag(R34,n)
                    m,st,tape,stats=fetch(path,'A',t,'groups',n)
                    point=read(path/'verified.json')['outcomes'][t]
                    require(m['semantic']==point['semantic'],'key')
                    end=dict(count=m['end'])
                    initial=read(path/'registration.json')['spec']['ancestor']['key']
                p=path/'A'/t/'dev.json'
                require(digest(p)==point['dev']['tape'],'dev')
                data.append(read(p));receipt_[suffix]=dict(initial=initial,before=m['semantic'],weights=m['weights'],dev=point['dev'],stats=end)
            if stage=='offline':require(len({v['initial'] for v in receipt_.values()})==1,'W states differ')
            report[prefix+'-'+stage+'-'+str(n)]=dict(details=receipt_,nominal_to_full=compare(data[0],data[1]),
                                       historical_to_nominal=compare(data[2],data[0]),historical_to_full=compare(data[2],data[1]))
    print('H-19',save(ROOT_N/'paired.json',report))
def driver(stage,label):
    require(label in NP,'condition')
    root=ROOT_N/stage/label
    if (root/'verified.json').is_file():
        for arm in 'AB':
            if stage=='offline':
                for n in A_BUDGET:fetch(root,arm,tagfit(label,n),'updates',n)
            else:fetch(root,arm,tag(R34,65536),'groups',65536)
        return
    if stage=='offline':offline_reg(label)
    else:online_reg(label)
    run_pair(Path(__file__),root,[stage,label])
if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='compare':tables()
    else:
        with patch.object(online,'TREAT',NP),patch.object(online,'ON',ROOT_N/'online'):
            if len(sys.argv)==4:
                require(sys.argv[2] in NP,'invalid label')
                (offline_worker if phase=='offline' else rx)(sys.argv[2],sys.argv[3])
            else:
                for kind in (['offline','online'] if phase=='all' else [phase]):
                    require(kind in ('offline','online'),'invalid phase')
                    for label in NP:driver(kind,label)
        if phase=='all':tables()
