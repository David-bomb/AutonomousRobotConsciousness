"""Final same-arm transitions R47, R48, RN49, E50 and M1. Never choose by evaluation."""
from phasefit112 import *
END_CODE=UCODE+EXTRA+[Path(__file__)]
def end_settings():
    r=read(F/'axisstart49/registration.json')
    require(r['ridge']==.1 and r['columns']==[623] and r['denom']==128,'east128')
    return dict(ridge=.1,mask=[623],reference_slots=r['units'],choice='first neutral own compression, recompute teacher shift')
def sign_end(k):
    root=WAY/k
    spec=dict(key=k,actor=PREV[k],parent=pair_input(pathspec(PREV[k])),maps=read(LAYOUT/'verified.json')['raw'],rule=schedule()[k])
    if k=='E50':
        spec.update(teacher=pair_input(pathspec('U46')),assignment=pair_input(pathspec('T46')),
                    panel=read(profile_base(k,False)/'verified.json')['raw'],params=end_settings())
    return paired_register(root,spec,END_CODE+raw_inputs())
def transition_east(dest,arm,key,origin,teacher,panel,report,units,options):
    setup();token='E50-0';p=origin[1]['net'];u=teacher[1]['net']
    require(initial_weights(p)==report['parent']==origin[0]['weights'] and initial_weights(u)==teacher[0]['weights'],'paired donors')
    require(options['mask']==[623] and options['ridge']==.1,'east')
    fold=act.adaptive_fold(p,panel,units,options['reference_slots'])
    save(dest/arm/'fold.json',fold)
    take=fold['a'];require(take is not None and not take['first'] and not take['later'],'E50 compression not neutral')
    rule=dict(registration=key,branch=token,unit='transform',budget=0,seed=95002,stage='E50',parent=origin[0]['semantic'],codec='zlib',
            teacher=teacher[0]['semantic'],inputs=dict(panel=report,params=options,units=units,fold=fold))
    net,data=act.apply_east(p,u,panel,take)
    require(not data['later_before'] and not data['start_before'],'fold')
    st=dict(net=tensor_tree(net),adam={},rng=globals_rng(),history=dict(selection=take,teacher=teacher[0]['semantic'],theta=data['theta']),
           queue=dict(i=0,positions=len(panel['head'])),counters=dict(updates=0,draws=data['fit']))
    folder=dest/arm/token
    res=obtain(folder,rule,False)
    if res is None:res=commit(folder,rule,st,pack(data),data)
    require(fingerprint(res[1])==fingerprint(st) and res[3]==data,'east roundtrip')
    if arm not in ('control','hist'):wait_peer(dest,arm,token,receipt(res[0]))
    return res,dict(selection=fold,effect=data)
def run_end(k,arm):
    setup();root=WAY/k;reg,spec=registered_spec(root)
    parent=pathspec(PREV[k]);labels=[k+'-'+str(n) for n in spec['rule']['thresholds']]+['score']
    extra=[] if k!='E50' else unit_files(arm)+packed_parent(pathspec('U46'),arm)+view_files(k,arm)
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*tail_inputs(),*peer_inputs(root,labels),*packed_parent(parent,arm),*extra])
    first=source_receipt(parent,arm)
    require(receipt(first[0])==spec['parent'] and spec['key']==k and spec['rule']==schedule()[k],'origin')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'maps')
    if k=='E50':
        teacher=source_receipt(pathspec('U46'),arm)
        require(receipt(teacher[0])==spec['teacher'] and receipt(source_receipt(pathspec('T46'),arm)[0])==spec['assignment'],'teacher')
        require(bundle(profile_base(k,False),arm)[1]['raw']==spec['panel'],'fresh RN49')
        panel,tr,stats=view_data(k,arm)
        res,report=transition_east(root,arm,reg,first,teacher,panel,stats,own_units(arm),spec['params'])
    else:
        res,report=prepared_online(root,arm,k,reg,first,rows,spec['rule'])
    local_assess(root,arm,k,res,reg,report,opened)
def measure_terminal():
    a,b=[measured(WAY/'M1',arm) for arm in ('A','B')]
    require(a==b,'commands')
    past=read(checked_index()['M1'].parent/'dev/rides.json')
    record=dict(archive=digest(A/'seal.json'),comparison=compare(past,a),status='verify the upstream genealogy separately',phases={})
    for k in NET_ORDER:
        ia=pathspec(k)
        both=pair_input(ia)
        q=source_receipt(ia,'A')
        measured_a=measured(WAY/k,'A')
        require(measured_a==measured(WAY/k,'B'),'dev tape '+k)
        record['phases'][k]=dict(parent=PREV[k],receipt=both,rule=schedule()[k],semantic=q[0]['semantic'],
                                  counts=q[1]['counters'],delta=tensor_diff(q[1]['net'],archival(k)),dev=read(WAY/k/'verified.json')['dev'])
    save(WAY/'terminal.json',record)
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    for k in labels.split(','):
        if k=='join':measure_terminal();continue
        require(k in ('R47','R48','RN49','E50','M1'),'phase')
        if mode=='run':sign_end(k);run_pair(Path(__file__),WAY/k,[k]);compare_late(k)
        else:run_end(k,mode)
