"""Recompute the paired teachers. No import of a historic runner or its evaluations."""
from transfer112 import *
import subprocess
from maze.interface import Move
from policy_impl import SIDE
PAIRS=X/'teachers'
CONTROL=X/'historic-teachers'
PROTOCOL=e(109)/'pair109.py'
CASES=F/'family-frontier/train.json'
HANDLERS=dict(teacher_fork_probe='drive choose_many',orientation_exploration='collect',rotation_probe='action_map transformed',
              retry_candidates='rides',paired_policy_suffix='branches',paired_policy_data='encode_map',second_policy_decisions='orientations')
P_CODE=ACTIVE_CODE+[PROTOCOL,Path(__file__),*[F/(k+'.py') for k in HANDLERS]]
def cpu_only():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True,warn_only=False)
    random.seed(95002);np.random.seed(95002);torch.random.default_generator.manual_seed(95002)
def check_sources():
    src=read(e(109)/'archive-v1/manifest.json')['files']
    for k in HANDLERS:
        file=F/(k+'.py')
        require(digest(file)==src[name(file)]['sha'],'teacher source '+k)
def pair_env():
    ns=dict(torch=torch,np=np,random=random,course=course,batch=batch,encode=policy_impl.encode,Navigator=Navigator,SIDE=SIDE,
            Move=Move,defaultdict=defaultdict,Counter=Counter)
    for k,sym in HANDLERS.items():history112.extract(F/(k+'.py'),sym.split(),ns)
    return SimpleNamespace(**ns)
def mknet(state):
    model=Navigator().eval()
    model.load_state_dict(state)
    return model
def teacher_origins(stage,control):
    require(stage in ('first','second'),'stage')
    if control:return ('R28','R34') if stage=='first' else ('H33','S37')
    if stage=='first':return transfer_input('W1'),transfer_input('A11')
    from apprentice112 import own_graduate
    return own_graduate('H33'),own_graduate('S37')
def teacher_folder(stage,control):return (CONTROL if control else PAIRS)/stage
def teacher_reg(stage,control):
    root=teacher_folder(stage,control)
    origins=teacher_origins(stage,control)
    check_sources()
    files=P_CODE+[A/'seal.json',e(109)/'archive-v1/manifest.json']
    if control:
        files+=[X/'dependencies.json',CASES,e(109)/stage/'hist/result.json']
        parents={k:digest(checked_index()[k]) for k in origins}
        data=digest(CASES)
    else:
        require((CONTROL/stage/'verified.json').is_file(),'first confirm protocol')
        parents={k:pair_input(v) for k,v in zip(('old','new'),origins)}
        data=bundle(LAYOUT,'A')[1]['raw']
    spec=dict(stage=stage,control=control,parents=parents,material=data,seed=95002,torch=torch.__version__,threads=1,
              batch=20,per_teacher=9 if stage=='first' else 1,sampling='E103-family28-cal/{tid}/{i}',anchors='E103-policy-anchor/{tid}')
    return pin(root,spec,files)
def save_np(p,data):
    f=io.BytesIO()
    np.savez_compressed(f,**data)
    return save(p,f.getvalue())
def inputs_pair(stage,arm):
    control=arm=='hist'
    root=teacher_folder(stage,control)
    reg=read(root/'registration.json');spec=reg['spec']
    require(spec['control']==control and spec['stage']==stage and torch.__version__==spec['torch'],'registered')
    for s,h in reg['source'].items():require(digest(D/s)==h,s)
    origins=teacher_origins(stage,control)
    if control:
        files=[checked_index()[k] for k in origins]+[CASES,X/'dependencies.json']
    else:
        files=layout_files(arm)+[p for info in origins for p in packed_parent(info,arm)]
    opened=own_input(root,arm,files)
    if control:
        require(spec['material']==digest(CASES),'maps')
        tasks=read(CASES)['native']
        nets={k:mknet(archival(t)) for k,t in zip(('old','new'),origins)}
    else:
        info,b=bundle(LAYOUT,arm)
        require(spec['material']==b['raw'],'layout')
        tasks=info['family']['native']
        nets={}
        for k,t in zip(('old','new'),origins):
            m,st,_,_=source_receipt(t,arm)
            require(receipt(m)==spec['parents'][k],'parent mismatch')
            nets[k]=mknet(st['net'])
    rows={r['task_id']:r for r in tasks}
    require(len(rows)==len(tasks)==960,'native training only')
    return root/arm,rows,nets,opened
def run_chunks(stage,arm,index,nworkers):
    cpu_only()
    root,rows,nets,opened=inputs_pair(stage,arm)
    ns=dict(e=pair_env(),mode=stage,rows=rows,nets=nets,root=root,which='generated',save_np=save_np,SEED=95002,
            bind=save,digest=digest,read=read,check=require)
    history112.extract(PROTOCOL,['process'],ns)
    for offset in range(index*20,960,nworkers*20):
        ns['process'](offset)
        print(utc(),stage,arm,offset+20,flush=True)
    save(root/f'reads-{index}.json',sorted(opened))
def differences(p,m,old,proof):
    require(proof[m['tid']]==digest(old),'reference proof')
    other=read(old)
    require(digest(old.with_suffix('.npz'))==other['sha'],'reference arrays')
    delta=[k for k in ('tid','base','case','tags','orient','rejected') if m[k]!=other[k]]
    if m['sha']!=other['sha']:
        with np.load(old.with_suffix('.npz'),allow_pickle=False) as a,np.load(p.with_suffix('.npz'),allow_pickle=False) as b:
            for k in set(a.files)|set(b.files):
                if k not in a.files or k not in b.files or a[k].dtype!=b[k].dtype or a[k].shape!=b[k].shape or a[k].tobytes()!=b[k].tobytes():
                    delta.append('npz/'+k)
    return delta
def accept(stage,arm):
    control=arm=='hist';base=teacher_folder(stage,control);root=base/arm
    if control:
        rows={r['task_id']:r for r in read(CASES)['native']}
        ref=e(109)/stage/'hist'
        orig=read(ref/'result.json')
    else:rows={r['task_id']:r for r in bundle(LAYOUT,arm)[0]['family']['native']}
    issues={};stats=defaultdict(Counter);counts=Counter();records={};labels=dict(old={},new={})
    for tid,row in rows.items():
        p=root/'tasks'/(tid+'.json')
        x=read(p)
        records[tid]=digest(p)
        require(x['tid']==tid and x['sha']==digest(p.with_suffix('.npz')),'identity')
        if control:
            delta=differences(p,x,ref/'tasks'/p.name,orig['files'])
            if delta:issues[tid]=delta
        for k,r in x['base'].items():
            win=r['greedy']['success'];trials=r.get('sampled',[])
            successes=sum(z['success'] for z in trials)
            kind='greedy-finish' if win else 'recoverable' if successes else 'no-finish'
            stats[k].update(greedy=win,wins=successes,commands=r['greedy']['steps']+sum(z['steps'] for z in trials),
                            recoverable=int(kind=='recoverable'),points=len(x['case'][k]),fork_commands=sum(f['record']['steps'] for f in x['case'][k]))
            labels[k][tid]=dict(family=row['family'],kind=kind,sampled_wins=successes,greedy=bool(win))
        for t in x['tags']:counts[t['winner'] if t['kind']=='decision' else 'anchor']+=1
        counts['rejected']+=x['rejected']
    require(len(records)==960,'incomplete')
    result=dict(files=records,stats=stats,labels=labels,counts=counts,fail=issues,plan=digest(base/'registration.json'),order=list(rows))
    sha256=save(root/'result.json',result)
    report=dict(counts=counts,stats=stats,result=sha256,issues=len(issues),registration=result['plan'])
    print(utc(),stage,arm,report,flush=True)
    if control:
        require(not issues and not orig['fail'] and counts==orig['counts'] and labels==orig['labels'] and stats==orig['stats'],'archive differs')
        save(base/'verified.json',report)
    else:
        save(root/'done.json',report);wait_peer(base,arm,'complete',report)
def hist_pair(stage,nworkers):
    root=teacher_folder(stage,True)
    teacher_reg(stage,True)
    workers=[]
    for i in range(nworkers):
        with (root/f'{utc().replace(":","-")}-{i}.log').open('xb') as f:
            workers.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8',__file__,stage,'chunk',str(i),str(nworkers)],stdout=f,stderr=subprocess.STDOUT))
    require([w.wait() for w in workers]==[0]*nworkers,'CPU worker failure')
    accept(stage,'hist')
if __name__=='__main__':
    stage,mode=sys.argv[1:3]
    if mode=='control':hist_pair(stage,int(sys.argv[3]))
    elif mode=='chunk':run_chunks(stage,'hist',*map(int,sys.argv[3:]))
    elif mode=='run':
        teacher_reg(stage,False)
        run_pair(Path(__file__),teacher_folder(stage,False),[stage])
    else:
        require(mode in ('A','B'),'arm')
        run_chunks(stage,mode,0,1);accept(stage,mode)
