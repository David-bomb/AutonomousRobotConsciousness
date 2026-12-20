"""Independent S38 to R45. Each register pins only its parent, declared train material, code and schedule."""
from latewire112 import *
import latewire112
PREFIX=NET_ORDER[:NET_ORDER.index('T46')]
WAY=X/'late'
FRESH_MARGIN=X/'new-margin'
WAYCODE=FIT_CODE+[Path(__file__),Path(latewire112.__file__),*plan_input()]
def pathspec(k,root=WAY):
    if k=='S38':return own_graduate(k)
    spec=schedule()[k]
    b=spec['thresholds'][-1]
    return root/k,k+'-'+str(b),'groups' if 'settings' in spec else 'updates' if b else 'transform',b
def stem(k):return {**{k:BENDS for k in ('L38','D43','W44')},'W45':FRESH_MARGIN}.get(k,LAYOUT)
def initial_parent(k,root=WAY):
    return pathspec('R44' if k=='margin' else PREV[k],root)
def signed(k,root=WAY):
    location=FRESH_MARGIN if k=='margin' else root/k
    inputs=initial_parent(k,root)
    previous=pair_input(inputs)
    source=stem(k)
    assert source.is_relative_to(X)
    seal=read(source/'verified.json')
    spec=dict(code=k,condition='new',data=seal['raw'],parent=previous,source=name(source),schedule=schedule().get(k),
              maps=read(LAYOUT/'verified.json')['raw'],rule='same-arm inputs only, prescribed final threshold, no dev feedback')
    return paired_register(location,spec,WAYCODE+raw_inputs())
def training_material(k,arm):
    if k in ('L38','D43','W44'):return read_bends(arm)
    if k=='W45':
        data,desc=bundle(FRESH_MARGIN,arm)
        return data,native_input(bundle(LAYOUT,arm)[0]['family']['native'])
    return bundle(LAYOUT,arm)[0]
def read_files(k,arm):
    if k in ('L38','D43','W44'):return turn_files(arm,'raw' if k=='L38' else 'diagonal')
    if k=='W45':return layout_files(arm,FRESH_MARGIN)
    return []
def common_guard(k,arm,root,reg,spec,additional=None):
    parent=initial_parent(k)
    endpoints=[k+'-'+str(n) for n in spec['schedule']['thresholds']] if spec['schedule'] else []
    endpoints+=['complete','score']
    files=[*raw_inputs(),*layout_files(arm),*packed_parent(parent,arm),*plan_input(),*peer_inputs(root,endpoints),*read_files(k,arm),*(additional or [])]
    opened=own_input(root,arm,files)
    prior=source_receipt(parent,arm)
    require(receipt(prior[0])==spec['parent'] and initial_weights(prior[1]['net'])==prior[0]['weights'],'wrong donor')
    require(bundle(LAYOUT,arm)[1]['raw']==spec['maps'] and spec['code']==k and spec['condition']=='new','schedule')
    require(bundle(stem(k),arm)[1]['raw']==spec['data'],'train receipt')
    return opened,prior
def local_assess(folder,arm,k,res,reg,series,opened,extra=None):
    m,st=res[:2];before=fingerprint(st)
    with torch.random.fork_rng(devices=[0]):
        actor=act.cuda_policy(st['net'])
        dev=action_dev(actor,folder/arm)
    require(dev['weights']==m['weights'] and before==fingerprint(st),'evaluation write')
    wait_peer(folder,arm,'score',dev)
    result=dict(stage=k,registration=reg,proof=receipt(m),end=m['end'],dev=dev,track=series,extra=extra or {})
    save(folder/arm/'reads.json',sorted(opened))
    save(folder/arm/'done.json',result)
    print(utc(),arm,k,dev['wins'],m['weights'],flush=True)
def advance_one(k,arm):
    setup();require(k in (*PREFIX,'margin'),'phase')
    root=FRESH_MARGIN if k=='margin' else WAY/k
    reg,spec=registered_spec(root)
    opened,start=common_guard(k,arm,root,reg,spec)
    require(schedule().get(k)==spec['schedule'],'changed schedule')
    material=training_material(k,arm)
    if k=='margin':
        payload,detail=mx.margin_bank(act.cpu_policy(start[1]['net']),material['family']['native'],root/arm)
        save(root/arm/'reads.json',sorted(opened));close(root,arm,reg,payload,detail);return
    if 'settings' in spec['schedule']:
        res,report=prepared_online(root,arm,k,reg,start,material,spec['schedule'])
    else:res,report=early_prep(root,arm,k,reg,start,material,spec['schedule'])
    require(res[0]['identity']['budget']==spec['schedule']['thresholds'][-1],'end')
    local_assess(root,arm,k,res,reg,report,opened)
def measured(root,arm):
    d=root/arm;entries=read(d/'done.json')
    require(read(root/'verified.json')==entries and entries['registration']==digest(root/'registration.json'),'seal')
    require(digest(d/'dev.json')==entries['dev']['tape'],'assessment')
    return read(d/'dev.json')
def compare_late(k,root=WAY):
    base=root/k
    a,b=[measured(base,s) for s in ('A','B')]
    require(a==b,'commands')
    past=read(checked_index()[k].parent/'dev/rides.json')
    record=dict(compared=digest(base/'verified.json'),old_vs_new=compare(past,a))
    if PREV[k]!='S38':record['previous']=compare(measured(root/PREV[k],'A'),a)
    else:
        p=own_graduate('S38');f=p[0]/'A'/p[1]/'dev.json'
        if f.is_file():record['previous']=compare(read(f),a)
    save(base/'paired.json',record)
    print(k,'archive → A/B',record['old_vs_new']['left'],record['old_vs_new']['right'],flush=True)
def operate(k):
    signed(k);root=FRESH_MARGIN if k=='margin' else WAY/k
    run_pair(Path(__file__),root,[k])
    if k!='margin':compare_late(k)
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    if mode=='run':
        for k in (['R39','L38','R40','D43','R43','W44','R44','margin','W45','R45'] if labels=='all' else labels.split(',')):operate(k)
    else:advance_one(labels,mode)
