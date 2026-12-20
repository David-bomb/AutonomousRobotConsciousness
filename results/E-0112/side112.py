"""Reproduce the 771 side investigations using train certificates, independent S37 and second teachers."""
from stock112 import *
import re
from maze.grid import wave
SHAPE=e(18)/'audit/audit_splits.py'
DEC=F/'side-passage-native-decisions'
SIDE_CODE=FRESH_CODE+[Path(__file__),X/'stock112.py',E9_ROOT/'side109.py',SHAPE,F/'protocol.py',
             *[F/(n+'.py') for n in ('frontier_data','observed_side_passages','side_passage_transfer_probe')]]
def shelf():
    return X/'checks/side'/digest(Path(__file__))[:10]
def functions():
    ns=dict(course=course,wave=wave,hashlib=hashlib,json=json,re=re,sha256=hashlib.sha256,LEVELS=('tight','one','three','native'))
    for src,names in ((SHAPE,['validated_rows','shape']),(F/'protocol.py',['identity']),(F/'frontier_data.py',['register_row']),
              (F/'observed_side_passages.py',['levels']),(F/'side_passage_transfer_probe.py',['at_choice'])):
        history112.extract(src,names,ns)
    return ns
def authorized():
    ref=read(DEC/'result.json')['cases']
    shapes=set();pilot=[]
    for t,h in ref.items():
        p=DEC/'cases'/(t+'.json')
        require(digest(p)==h,'certificate')
        d=read(p)
        shapes.add(d['narrow_geometry'])
        if d['group']=='pilot':pilot.append(t)
    sh=functions()['shape']
    require(len(pilot)==240 and len(ref)==771 and not shapes&{sh(r['grid']) for r in course.assess_rows('dev')},'train admission')
    return save(shelf()/'eligibility.json',dict(shapes=sorted(shapes),pilot=sorted(pilot)))
def binding(arm):
    if arm=='hist':
        old=E9_ROOT/'native/hist'
        t=CONTROL/'second/hist'
        return dict(pool=read(old/'result.json')['pool'],actor=digest(checked_index()['S37']),second=read(t.parent/'verified.json')['result'])
    return dict(pool=read(INVENTORY/'verified.json')['raw'],actor=pair_input(own_graduate('S37')),second=read(PAIRS/'second/verified.json')['result'])
def register_side(hist):
    contract=dict(mode='hist' if hist else 'fresh',teacher=binding('hist' if hist else 'A'),seed=95002,
          criterion='>=45 helpful across >=6 families, >=15 outside the 240 pilot IDs, >=8 protective. Confirmed geometry only.',
          cert=authorized() if hist else digest(shelf()/'eligibility.json'))
    if hist:
        require(digest(shelf()/'eligibility.json')==contract['cert'],'cert')
        return pin(shelf(),contract,[*SIDE_CODE,*raw_inputs(),stock_proof()])
    require(contract['cert']==read(shelf()/'verified.json')['cert'],'signed eligibility')
    return paired_register(SIDESET,contract,[*SIDE_CODE,*raw_inputs(),stock_proof(),shelf()/'verified.json'])
def prepare_side(arm):
    hist=arm=='hist'
    root=shelf() if hist else SIDESET
    t=root/arm
    if hist:
        cpu_only();plan=read(root/'registration.json');spec=plan['spec'];reg=digest(root/'registration.json')
        require(all(digest(D/p)==v for p,v in plan['source'].items()),'source')
        origin=E9_ROOT/'native/hist/pool.json'
        require(digest(origin)==spec['teacher']['pool'],'S38 base')
        native=native_input(read(CASES)['native'])
        require(digest(checked_index()['S37'])==spec['teacher']['actor'],'S37')
        model=mknet(archival('S37'))
        pool=read(origin)['best']
        second=CONTROL/'second/hist'
        opened=set()
    else:
        setup();reg,spec=registered_spec(root)
        pt=own_graduate('S37')
        files=[*raw_inputs(),*layout_files(arm,INVENTORY),*layout_files(arm),*packed_parent(pt,arm),
              *teacher_files(PAIRS/'second',arm),shelf()/'eligibility.json',*peer_inputs(root,['complete'])]
        opened=own_input(root,arm,files)
        b,r=bundle(INVENTORY,arm)
        require(r['raw']==spec['teacher']['pool'],'pool')
        pool=b['best']
        native=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        m,st=source_receipt(pt,arm)[:2]
        require(receipt(m)==spec['teacher']['actor'],'actor')
        model=mknet(st['net'])
        second=own_teacher('second',arm)[0]
    require(digest(second/'result.json')==spec['teacher']['second'],'matched second')
    require(digest(shelf()/'eligibility.json')==spec['cert'],'eligibility')
    choices=read(shelf()/'eligibility.json')
    def checked(p,h):
        require(digest(p)==h,'wrong case '+name(p))
        return p
    ctx=functions()
    ctx.update(root=t,e=pair_env(),pool=pool,rows=native,labels=read(second/'result.json')['files'],actor=model,
        which=arm if not hist else 'reference',K=second.parent.parent,SEED=95002,cert=set(choices['shapes']),filesame=checked,
        bind=save,obj=save,np=np,io=io,check=require,read=read,deepcopy=copy.deepcopy)
    if hist:ctx['which']='hist'
    # Reuse the per-task work. In the archived control compare only with the independently frozen original.
    if hist:ctx.update(oldfile=lambda p:p,J=DEC)
    history112.extract(E9_ROOT/'side109.py',['process'],ctx)
    return root,t,reg,spec,ctx,set(choices['pilot']),opened
def run_side(arm):
    root,home,reg,spec,ctx,pilot,opened=prepare_side(arm)
    assert ctx['which']==home.name
    hist=arm=='hist'
    keys=sorted(ctx['pool'])
    stats=Counter();arrays=defaultdict(list);withheld=[];cases={};parents=[]
    for i,k in enumerate(keys,1):
        p=home/'tasks'/(k+'.json')
        require(ctx['process'](k)==k,'task')
        cases[k]=digest(p);d=read(p)
        if i%80==0:print(utc(),arm,i,len(keys),len(parents),'withheld',len(withheld),flush=True)
        if d.get('withheld'):
            withheld.append(k);continue
        stats.update(maps=1,choices=d['counterfactual'] is not None,original=d['original']['success'])
        if 'file' not in d:continue
        parents.append(dict(task=k,family=d['family'],helpful=d['helpful'],step=d['step']))
        stats.update(helpful=d['helpful'],protective=not d['helpful'])
        require(digest(p.with_suffix('.npz'))==d['file'],'npz')
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as rec:
            for name_,v in rec.items():arrays[name_].append(v)
    merged={k:np.concatenate(v) for k,v in arrays.items()}
    if hist:
        ref=E9_ROOT/'side/hist'
        actual=read(ref/'result.json')
        require(actual['parents']==parents and actual['stats']==stats and not withheld,'historical classification')
        require(digest(ref/'native-states.npz')==actual['file'],'old states')
        with np.load(ref/'native-states.npz',allow_pickle=False) as z:
            require(set(z.files)==set(merged) and all(merged[k].dtype==z[k].dtype and np.array_equal(merged[k],z[k]) for k in z.files),'old tensors')
    source=save_np(home/'native-states.npz',merged)
    helpful=[p for p in parents if p['helpful']]
    ext=sum(p['task'] not in pilot for p in helpful)
    fam=len({p['family'] for p in helpful})
    gate=len(helpful)>=45 and fam>=6 and ext>=15 and stats['protective']>=8
    d=save(home/'result.json',dict(registration=reg,cases=cases,parents=parents,stats=stats,file=source,
             extension=ext,families=fam,eligible_fixed_pilot=gate,withheld=withheld))
    summary=dict(registration=reg,result=d,file=source,stats=stats,extension=ext,families=fam,withheld=len(withheld),cert=spec['cert'],gate=gate)
    if not hist:
        save(home/'read-set.json',sorted(opened))
        wait_peer(root,arm,'complete',summary)
    save(home/'done.json',summary)
    print(arm,summary)
    require(gate,'insufficient supervision')
    if hist:save(root/'verified.json',summary)
if __name__=='__main__':
    phase_mode=sys.argv[1]
    if phase_mode=='control':register_side(True);run_side('hist')
    elif phase_mode=='run':register_side(False);run_pair(Path(__file__),SIDESET,[])
    else:run_side(phase_mode)
