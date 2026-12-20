"""H-19. If and only if the absent starts supply new W28 winners, compare the pre-supplement W network.
Do not augment the primary tape or use a late checkpoint. Observe R28 and R34 at the original 65,536 threshold.
"""
from shortgoals112 import *
import nativecut112 as nc
PORTION=['WP','APP','AP1','AP0']
TX.update({k:ROOT_N/'offline'/k for k in PORTION})
ADD=EXTRA_CODE+[Path(__file__),X/'shortgoals112.py',Path(nc.__file__)]
def status():
    proof=read(PACKED/'verified.json')['detail']
    diff=proof['native_extra']
    v=read(nc.NATIVE_CUT/'verified.json')
    require(v['registration']==digest(nc.NATIVE_CUT/'registration.json') and
            v['detail']['before']==diff['nominal'] and v['detail']['missing']==diff['missing'],'entry')
    require(len(diff['added'])>0 and diff['nominal']['tasks']+len(diff['added'])==proof['native']['tasks'],'no material change')
    return v,proof
def mini_register(k):
    v,p=status();input_=pair_input(w_parent(k));steps=W_BUDGET if k=='WP' else A_BUDGET
    banks=dict(native=v['detail']['before'])
    if k!='WP':
        banks['goal']={'0':read(OLD/'verified.json')['goal'],'1':p['goal'],'P':read(BASE_NOM/'verified.json')['detail']['before']}[k[2]]
    return paired_register(TX[k],dict(label=k,primary=False,study='H-19B. W28 on measured inputs at original thresholds, eligibility rejected. Diagnostic only.',
                parent=input_['key'],weights=input_['weights'],state=input_['parts'],sites=steps,banks=banks,dev=steps,
                coverage=v['detail']['visited'],omitted=p['native_extra']['added'],seed=95002,rate=.0001,T=.25,grad_clip=1.,
                loss='weighted terminal reward x CE',batch=96,transfer='weights only' if k=='WP' else 'full WP at 8192'),
                ADD+raw_inputs())
def needed(arm,k):
    files=layout_files(arm,nc.NATIVE_CUT)+fileset(nc.NATIVE_CUT/arm,'native')
    if k=='WP':return files
    if k[2]=='0':return files+[OLD/'verified.json',OLD/'registration.json',*fileset(OLD,'goal')]
    root=BASE_NOM if k[2]=='P' else PACKED
    return files+layout_files(arm,root)+fileset(root/arm,'goal')
def thin_arm(k,arm):
    def get(label,kind):
        if kind=='goal':return nom_bank(label,kind) if k[2]=='P' else now_bank(label,kind)
        info,q=bundle(nc.NATIVE_CUT,label)
        require(not q['detail']['full'] and info['source']['unseen']==q['detail']['missing'],'thin')
        return Samples(nc.NATIVE_CUT/label,'native',q['detail']['before'])
    with patch.multiple(train,data_files=needed,now_bank=get):fit_arm(k,arm)
def online_sign(k):
    v,p=status()
    name0=R28 if k=='WP' else R34
    cfg=[c for c in src(name0) if c['budget']<=65536]
    require(cfg and cfg[-1]['budget']==65536,'cutoff')
    paired_register(ROOT_N/'online'/k,dict(label=k,primary=False,study='H-19B. Nominal W28 paired deployment.',
                   ancestor=pair_input(rx_parent(k)),name=name0,budgets=cfg,input_type='weights only from WP8192 or AP*24576',
                   layout=read(LAYOUT/'verified.json')['raw'],measure=[65536],coverage=v['detail']['visited']),
                   ADD+raw_inputs()+[X/'resolved.json'])
def evaluate():
    out={}
    for l,r in (('WP','W1'),('W0','WP'),('APP','A1P'),('AP0','A10'),('AP1','A11'),('APP','AP1'),('A0P','APP'),('APP','A11')):
        for phase,n in [('offline',x)for x in (W_BUDGET if l[0]=='W' else A_BUDGET)]+[('online',65536)]:
            summary={};data=[]
            for k in (l,r):
                sale=phase=='offline'
                root=TX[k] if sale else (ROOT_N/'online' if 'P' in k else ON)/k
                token=tagfit(k,n) if sale else tag(R28 if k[0]=='W' else R34,n)
                result=read(root/'verified.json')
                require(result['registration']==digest(root/'registration.json'),'registration')
                point=result['records'if sale else'outcomes'][token]
                m=fetch(root,'A',token,'updates'if sale else'groups',n)[0]
                f=root/'A'/token/'dev.json'
                require(digest(f)==point['dev']['tape'] and point['dev']['weights']==m['weights'],'dev')
                summary[k]=dict(receipt=receipt(m),end=m['end'],dev=point['dev'])
                data.append(read(f))
            out[f'{l}-{r}-{phase}-{n}']=dict(verified=summary,paired=compare(*data))
    print('H-19B',save(ROOT_N/'small.json',out))
if __name__=='__main__':
    phase=sys.argv[1]
    with patch.object(online,'TREAT',PORTION),patch.object(online,'ON',ROOT_N/'online'):
        if len(sys.argv)==4:
            require(sys.argv[2] in PORTION,'entry')
            (thin_arm if phase=='offline' else rx)(sys.argv[2],sys.argv[3])
        elif phase!='compare':
            for stage in (['offline','online'] if phase=='all' else [phase]):
                require(stage in ('offline','online'),'phase')
                for k in PORTION:
                    root=ROOT_N/stage/k
                    if not (root/'verified.json').is_file():
                        (mini_register if stage=='offline' else online_sign)(k)
                        run_pair(Path(__file__),root,[stage,k])
    if phase in ('all','compare'):evaluate()
