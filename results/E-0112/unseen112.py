"""Terminal native attempts from three policies followed by a matched two-direction S37 search."""
from panels112 import *
import side112
from maze.grid import wave
REMAINDER=F/'remaining-native-rollouts'
INVERSION=F/'reverse-unreached-exploration'
AUGMENT=('unseen','returning')
ADMIT=X/'pool-before-remaining'
AUGCODE=PANEL_CODE+[Path(__file__),Path(side112.__file__),F/'remaining_native_rollouts.py',F/'reverse_own_traces.py',
    F/'reverse_unreached_exploration.py',F/'reverse_native_expansion.py',F/'frontier_data.py',F/'protocol.py',side112.SHAPE]
def augroot(step,hist):
    return X/'checks'/step/digest(Path(__file__))[:10] if hist else X/step
def unit(step):
    if step=='unseen':return {k:panel_origins()[ROLES[k]] for k in ('ancestor','broad','service')}
    return {'S37':own_graduate('S37')}
def basepool(step):return ADMIT if step=='unseen' else X/'unseen'
def history_tasks(step):
    old=read(LATE_STOCK)
    left=set(old['missing'])
    require(len(left)==257,'historical stock')
    if step=='returning':left-=read(REMAINDER/'result.json')['new'].keys()
    return sorted(left)
def enroll(step,hist):
    references=unit(step)
    plans=dict(mode=step,base=sha(pack(history_tasks(step))) if hist else read(basepool(step)/'verified.json')['raw'],
        policies={k:read((REMAINDER if step=='unseen' else INVERSION)/'registration.json')['actors'][k] if step=='unseen'
              else digest(checked_index()[k]) for k in references} if hist else {k:pair_input(p) for k,p in references.items()},
        streams=32,seed=95002,attempts=[16,32],order=list(references),pilot_limit=8 if step=='unseen' else 6,
        gate='4 in 3 families or 3 more in 3 families' if step=='unseen' else '3 recovered or 10 reached 24 in 3 families')
    root=augroot(step,hist)
    if hist:pin(root,plans,[*AUGCODE,stock_proof()])
    else:paired_register(root,plans,[*AUGCODE,augroot(step,True)/'verified.json'])
def batch_init(step,arm):
    hist=arm=='hist';root=augroot(step,hist)
    if hist:
        cpu_only();plan=read(root/'registration.json');spec=plan['spec'];reg=digest(root/'registration.json')
        require(all(digest(D/p)==v for p,v in plan['source'].items()),'code')
        native=native_input(read(CASES)['native'])
        left=history_tasks(step);require(sha(pack(left))==spec['base'],'predecessor')
        nets={}
        for k,r in unit(step).items():
            f=F/'runs'/r[1].removesuffix('-'+str(r[-1]))/str(r[-1])/'weights.pt' if step=='unseen' else checked_index()['S37']
            require(digest(f)==spec['policies'][k],'policy')
            nets[k]=mknet(torch.load(f,map_location='cpu',weights_only=True)['state'])
        opened=set()
    else:
        setup();reg,spec=registered_spec(root)
        refs=unit(step)
        opened=own_input(root,arm,[*layout_files(arm,basepool(step)),*layout_files(arm),
            *[p for x in refs.values() for p in packed_parent(x,arm)],*peer_inputs(root,['complete'])])
        earlier,v=bundle(basepool(step),arm)
        require(v['raw']==spec['base'],'pool')
        native=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        left=sorted(earlier['missing'])
        nets={}
        for k,r in refs.items():
            m,st=source_receipt(r,arm)[:2]
            require(receipt(m)==spec['policies'][k],'teacher')
            nets[k]=mknet(st['net'])
    require(set(left)<=native.keys() and len(set(left))==len(left),'training IDs')
    return root,reg,native,left,nets,opened
def reverse_functions():
    ctx=side112.functions()
    ctx['OPPOSITE']=[next(i for i,b in enumerate(Move) if b.value==(-a.value[0],-a.value[1])) for a in Move]
    history112.extract(F/'reverse_own_traces.py',['reversed_row'],ctx)
    history112.extract(F/'reverse_unreached_exploration.py',['backtrack'],ctx)
    return SimpleNamespace(**ctx)
def explore(api,net,row,inverse):
    t=row['task_id']
    back=inverse.reversed_row(row)
    dist={p:d for p,d,_ in wave(row['grid'],[course.locate(row['grid'],'B')])}
    seeds=[f'E103-unreached-bidirectional/{t}/{j}' for j in range(32)]
    directions={}
    for k,data in (('forward',row),('back',back)):
        trials=api.rides(net,[data],0.,95002)+api.collect(net,data,seeds)
        require(len(trials)==33 and all(v['name']==data['name'] and v['shortest']==data['feasible_length'] for v in trials),'two directions')
        directions[k]=trials
    valid=[];cache={}
    for ride in directions['back']:
        cmd=ride['commands']
        if cmd not in cache:cache[cmd]=inverse.backtrack(row,back,ride,dist)
        far,native=cache[cmd]
        valid.append(dict(outward=far,native=native))
    return dict(parent=t,**directions,inverse=valid,reverse_feasible=back['feasible_length'] is not None)
def collect_extra(step,arm):
    hist=arm=='hist';root,reg,native,left,nets,opened=batch_init(step,arm)
    api=pair_env();reverse=step=='returning';ops=reverse_functions() if reverse else None
    home=root/arm;by=defaultdict(list)
    for t in left:by[native[t]['family']].append(t)
    seed='E103-native-inverse/' if reverse else 'E103-unreached-native/'
    width=6 if reverse else 8
    pilot=sorted(t for fam,ts in by.items() for t in random.Random(seed+fam).sample(sorted(ts),min(width,len(ts))))
    if hist:require(pilot==read((INVERSION if reverse else REMAINDER)/'registration.json')['pilot'],'pilot')
    fam=lambda ids:{native[k]['family'] for k in ids}
    won={};first=set();outward=set();seen={};diagnostic={};exposure=defaultdict(Counter)
    count=0;fr=set();inv=set()
    for phase,ids in [('pilot',pilot),('further',sorted(set(left)-set(pilot)))]:
        if phase=='further' and not gate:break
        for t in ids:
            row=native[t];count+=1
            if count%10==0:print(utc(),step,arm,count,'of',len(left),len(won),flush=True)
            file=home/'tasks'/(t+'.json')
            if not file.exists():
                if reverse:data=explore(api,nets['S37'],row,ops)
                else:data={k:api.collect(net,row,[f'E103-original-unreached/{t}/{j}' for j in range(32)]) for k,net in nets.items()}
                save(file,data)
            data=read(file);seen[t]=digest(file)
            if reverse:
                if hist:require(data==read(INVERSION/'cases'/file.name),'both decisions '+t)
                for k in ('forward','back'):
                    exposure[k].update(attempts=33,commands=sum(r['steps'] for r in data[k]),wins=sum(r['success'] for r in data[k]))
                if max(v['outward'] for v in data['inverse'])>=24:outward.add(t)
                ok=[[v for v in data['forward'] if v['success']],[v['native'] for v in data['inverse'] if v['native'] and v['native']['success']]]
                if any(ok):
                    use=ok[0] or ok[1]
                    w=min(use,key=lambda s:(s['steps'],s['commands']))
                    won[t]=dict(record=verify_physical(row,w),source='add46')
                    (fr if ok[0] else inv).add(t)
                    alt=min(ok[0]+ok[1],key=lambda s:(s['steps'],s['commands']))
                    if alt!=w:diagnostic[t]=dict(selected=w,other=alt)
            else:
                found=[]
                for k,records in data.items():
                    require(len(records)==32,'full range')
                    if hist:require(records==read(REMAINDER/'cases'/t/(k+'.json'))['rides'],'common uniforms '+t)
                    for n in (16,32):
                        exposure[k+str(n)].update(attempts=n,commands=sum(r['steps'] for r in records[:n]),wins=sum(r['success'] for r in records[:n]))
                    if any(v['success'] for v in records[:16]):first.add(t)
                    found.extend((r['steps'],r['commands'],k,i,r) for i,r in enumerate(records) if r['success'])
                if found:
                    _,_,k,j,r=min(found,key=lambda v:v[:4])
                    won[t]=dict(record=verify_physical(row,r),source='add22',locator=[k,j])
        if phase=='pilot':
            if reverse:gate=len(won)>=3 or (len(outward)>=10 and len(fam(outward))>=3)
            else:gate=(len(won)>=4 and len(fam(won))>=3) or (len(won.keys()-first)>=3 and len(fam(won.keys()-first))>=3)
            save(home/'pilot.json',dict(ids=pilot,wins=sorted(won),first=sorted(first),outward=sorted(outward),gate=gate))
            if hist:require(gate==read((INVERSION if reverse else REMAINDER)/'pilot.json')['expand'],'historical gate')
    eligible=(len(inv)>=20 and len(fam(inv))>=4) if reverse else (len(won)>=12 and len(fam(won))>=4)
    detail=dict(accepted=len(won),remaining=len(left)-len(won),checked=count,first=len(first),direct=len(fr),inverse=len(inv),
                outward=len(outward),gate=gate,eligible=eligible,changes=len(diagnostic),exposure=exposure)
    payload=dict(best=won,missing=sorted(set(left)-set(won)),files=seen,differences=diagnostic,gate=digest(home/'pilot.json'))
    if hist:
        expected={t:q for t,q in extra_legacy().items() if q['source']==('add46' if reverse else 'add22')}
        require(won==expected and eligible,'certified')
        save(root/'verified.json',dict(registration=reg,data=save(home/'result.json',payload),detail=detail))
    else:
        save(home/'read-set.json',sorted(opened));close(root,arm,reg,payload,detail)
        require(gate and eligible,'supplementary population differs, inspect contract')
    print(step,arm,detail)
if __name__=='__main__':
    phase_mode=sys.argv[2]
    for step in sys.argv[1].split(','):
        require(step in AUGMENT,'step')
        if phase_mode=='control':enroll(step,True);collect_extra(step,'hist')
        elif phase_mode=='run':enroll(step,False);run_pair(Path(__file__),augroot(step,False),[step])
        else:collect_extra(step,phase_mode)
