"""Physical execution of native prefixes and release positions. Uses its own R28 pair and R34 executor."""
from reversal112 import *
PREFIXES=X/'prefixes'
LONG=mt.MATCH/'long-bank'
PCODE=RCODE+[Path(__file__),F/'achieved_prefix_native.py',F/'achieved_prefix_release.py']
def prefix_ref():return X/'checks/prefixes'/digest(Path(__file__))[:10]
def long_ref():return X/'checks/matched/long'/(digest(Path(mt.__file__))[:10]+'-own')
def prefix_plan(hist):
    earlier=CONTROL/'first' if hist else PAIRS/'first'
    src=long_ref()/'origins.z' if hist else LONG/'A/origins.z'
    spec=dict(actor=digest(checked_index()['R34']) if hist else pair_input(r34point()),teacher=read(earlier/'verified.json')['result'],
              pairs=digest(src),seed=95002,order=['greedy-near','witness-near','greedy-far','witness-far'],
              release=[30,4],semantics='strictly shorter; ties keep first, then compare across sources lexicographically')
    if hist:pin(prefix_ref(),spec,[*PCODE,long_ref()/'verified.json'])
    else:paired_register(PREFIXES,spec,[*PCODE,prefix_ref()/'verified.json'])
def prefix_api():
    ctx=dict(torch=torch,course=course,choose_many=pair_env().choose_many,Counter=Counter,defaultdict=defaultdict)
    for k,s in [('achieved_prefix_native','trial'),('achieved_prefix_release','trace')]:history112.extract(F/(k+'.py'),[s],ctx)
    return SimpleNamespace(**ctx)
def prefix_worker(arm):
    hist=arm=='hist'
    root=prefix_ref() if hist else PREFIXES
    base=long_ref() if hist else LONG/arm
    native,parent,net,reg,spec,opened=role_setup(root,arm,[] if hist else [*layout_files(arm,LONG),base/'origins.z'])
    if hist:spec=read(root/'registration.json')['spec']
    require(spec['pairs']==digest(base/'origins.z'),'pair file')
    if not hist:require(bundle(LONG,arm)[1]['detail']['source']==spec['pairs'],'long-teacher receipt')
    files=read(parent/'result.json')['files'];api=prefix_api()
    paired={k:v for k,v in json.loads(zlib.decompress((base/'origins.z').read_bytes())).items() if v}
    if hist:require(len(paired)==442,'long pairs')
    f=pair_env()
    baselines=defaultdict(dict);initial={};saved={};matrix={};per=defaultdict(Counter);rescued=set();controls={}
    for band in ('near','far'):
        keys=sorted(paired)
        for i in range(0,len(keys),20):
            part=keys[i:i+20]
            rows=[paired[k][band]['task'] for k in part]
            rides=f.rides(net,rows,0.,95002)
            if hist:require(rides==read(F/'long-achieved/baseline/online34/train'/band/f'{i:04}.json'),'R34 modified target '+str(i))
            for k,r in zip(part,rides,strict=True):baselines[k][band]=r
    for i,(t,b) in enumerate(sorted(paired.items()),1):
        row=native[t];old=tape_first(t,parent,files);initial[t]=old
        trial={}
        for band in ('near','far'):
            trial['greedy-'+band]=baselines[t][band]['commands']
            trial['witness-'+band]=b[band]['record']['commands']
        require(list(trial)==spec['order'],'tiebreak')
        out=api.trial(net,row,trial);matrix[t]=out
        if hist:require(out==read(F/'achieved-prefix-native/cases'/(t+'.json'))['arms'],'native-prefix '+t)
        for k,r in out.items():
            n=r['prefix_used'];tape=r['record']
            require(tape['commands'][:n]==trial[k][:n] and n<=tape['steps'],'physical')
            changed=not old['commands'].startswith(tape['commands'][:n])
            require(changed or tape==old,'unchanged prefix')
            per[k].update(maps=1,commands=tape['steps'],prefix=n,wins=tape['success'])
            if tape['success']:
                if not old['success'] and not r['ended_in_prefix'] and changed:rescued.add(t)
                if t not in saved or tape['steps']<saved[t]['record']['steps']:saved[t]=dict(arm=k,record=tape)
        if i%80==0:print(utc(),arm,'prefix',i,len(saved),flush=True)
    family_count=len({native[t]['family'] for t in rescued})
    gate=len(rescued)>=30 and family_count>=4
    result=dict(gate=gate,stats=per,helped=len(rescued),families=family_count,selected=len(saved),maps=len(paired))
    source=save(root/arm/'attempts.z',zlib.compress(encode_material(dict(staged=baselines,base=initial,runs=matrix)),4))
    save(root/arm/'gate.json',result)
    require(gate,'release eligible')
    release=Counter();gained=set()
    for i,(t,b) in enumerate(sorted(paired.items()),1):
        case=api.trace(net,native[t],b['near'],b['far'],initial[t],matrix[t])
        # File insertion order determines release-source order in the historical union.
        case=json.loads(json.dumps(case,ensure_ascii=False,allow_nan=False))
        if hist:
            prior=read(F/'achieved-prefix-release/cases'/(t+'.json'))
            require(all(case[k]==prior[k] for k in case),'release transitions')
            require(list(case['native_records'])==list(prior['native_records']),'ordered thresholds')
        controls[t]=case
        require(case['native_records']['0']==initial[t],'unreleased')
        release.update(maps=1,trips=len(case['native_records']),commands=sum(r['steps'] for r in case['native_records'].values()))
        if not initial[t]['success'] and any(r['success'] for r in case['native_records'].values()):gained.add(t)
        if i%80==0:print(utc(),arm,'release',i,release['trips'],flush=True)
    result.update(release=release,rescued=len(gained))
    info=dict(best=saved,release=controls,source=source)
    if hist:
        ref=read(F/AUXILIARY[2])
        require(saved==ref['best'] and len(rescued)==ref['rescues_after_release'] and ref['online_probe_eligible']==gate,'chosen')
        save(root/'verified.json',dict(registration=digest(root/'registration.json'),detail=result,hash=sha(encode_material(info))))
    else:
        save(root/arm/'read-set.json',sorted(opened));close(root,arm,reg,info,result)
    print(name(root),result)
if __name__=='__main__':
    if sys.argv[1]=='control':prefix_plan(True);prefix_worker('hist')
    elif sys.argv[1]=='run':prefix_plan(False);run_pair(Path(__file__),PREFIXES,[])
    else:prefix_worker(sys.argv[1])
