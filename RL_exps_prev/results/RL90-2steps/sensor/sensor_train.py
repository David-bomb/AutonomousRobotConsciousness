"""Учитель получает только явно выбранные учебные карты. Действия физически исполняются по одному."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from collections import Counter
import argparse,json,hashlib
import numpy as np
import torch
from sensor_policy import HERE,ROOT,cp,features,beliefs,MOVES,Net,Early,INCUMBENT
from maze.environment import Environment,Status
student=import_module('results.E-0016.data')
tutor=import_module('results.RL-2steps.shared.teacher')
BANKS={'train':ROOT/'results/E-0016/data/train.jsonl','aux':ROOT/'results/E-0016/sequence/train.jsonl','dev':ROOT/'results/E-0016/data/dev.jsonl'}

def file_hash(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(bank): return [json.loads(s) for s in BANKS[bank].read_bytes().splitlines()]

def train_rows(n,seed):
    train,aux,dev=[rows(k) for k in ('train','aux','dev')]
    assert len({r['geometry'] for r in train+aux+dev})==len(train+aux+dev)
    rng=np.random.default_rng(seed); chosen=[]
    if n==len(train)+len(aux):
        pool=train+aux
        rng.shuffle(pool)
        return pool
    if n%8 or n>2*min(len(train),len(aux)):
        raise ValueError('The balanced sample needs a multiple of 8 within both source capacities.')
    for bank in [train,aux]:
        for k in range(1,5):
            by=[r for r in bank if r['tier']==f'H{k}']; rng.shuffle(by); chosen.extend(by[:n//8])
    rng.shuffle(chosen); return chosen

def write(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8'); tmp.replace(path)

def augment_job(job):
    r,folder,source,draws=job; target=folder/(r['name']+'.npz')
    if target.exists(): return
    with np.load(source/(r['name']+'.npz')) as original: a=dict(original)
    if 'x' in a:
        env=Environment(student.level(r),health_period=2); prev=(None,None); seen=set(); vals=[]
        for index in range(len(a['actions'])+1):
            if env.status is not Status.RUNNING or cp.complete(env.view.memory) or env.steps>=105: break
            v=env.view; key=v,prev
            legal=np.asarray([student_move(v.window,(1,1),m) is not None for m in MOVES])
            if legal.sum()>1 and key not in seen:
                seen.add(key);vals.append(beliefs(v,prev,draws).astype('f2'))
            if index<len(a['actions']):
                prev=v.fuel_distance,v.repair_distance;env.step(MOVES[a['actions'][index]])
        assert len(vals)==len(a['x']),(len(vals),len(a['x']),r['name'])
        a['x']=np.concatenate([a['x'],np.stack(vals)],axis=2)
    np.savez_compressed(target,**a)

from maze.grid import destination as student_move

def augment(args):
    source=HERE/args.folder; folder=HERE/args.output; folder.mkdir(exist_ok=True)
    registered=json.loads((source/'bank.json').read_bytes()); selected={s[0] for s in registered['maps']}
    bank=[r for r in rows('train')+rows('aux') if r['name'] in selected];assert len(bank)==len(selected)
    write(folder/'bank.json',dict(source=args.folder,source_sha256=file_hash(source/'bank.json'),draws=args.draws))
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(None,False)) as pool:
        for i,_ in enumerate(pool.map(augment_job,[(r,folder,source,args.draws) for r in bank]),1):
            if i%50==0: print('augmented',i,flush=True)

def collect_job(job):
    r,folder,index=job; path=folder/(r['name']+'.npz')
    if path.exists(): return
    env=Environment(student.level(r),health_period=2); teacher=tutor.Teacher(env.level)
    rng=np.random.default_rng(int(r['geometry'][:12],16)); prev=(None,None); events=[]; actions=[]; seen=set()
    if AGENT is not None: AGENT.reset()
    while env.status is Status.RUNNING and not cp.complete(env.view.memory) and env.steps<105:
        v=env.view; key=(v,prev); x,legal=features(v,prev)
        score=teacher.scores(env); viable=score<tutor.INF; best=viable&(score==score.min()); signs=teacher.gradients(env)
        if legal.sum()>1 and key not in seen:
            seen.add(key); events.append((x.astype('f2'),legal,score,signs))
        if not best.any(): break
        candidates=np.where(best)[0]; action=int(rng.choice(candidates))
        if AGENT is not None:
            action=int(AGENT.scores(v,prev).argmax())
            if not viable[action] and index%4: action=int(rng.choice(candidates))
        elif index%5 and rng.random()<(.26 if index%2==0 else .12):
            action=int(rng.choice(np.where(legal)[0]))
        actions.append(action); prev=v.fuel_distance,v.repair_distance; env.step(MOVES[action])
    data=dict(actions=np.array(actions,'u1'),name=r['name'],geometry=r['geometry'],outcome=env.status.name,complete=cp.complete(env.view.memory))
    if events: data.update(dict(zip(('x','legal','q','sign'),map(np.stack,zip(*events)))))
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**data); tmp.replace(path)

AGENT=None; LATE=None

def init(model,late):
    global AGENT,LATE
    torch.set_num_threads(1)
    AGENT=Early(HERE/model) if model else None
    if late: LATE=cp.load(INCUMBENT.read_bytes())

def collect(args):
    bank=train_rows(args.maps,args.seed); folder=HERE/args.folder; folder.mkdir(exist_ok=True)
    write(folder/'bank.json',{'seed':args.seed,'sources':{s:file_hash(BANKS[s]) for s in ('train','aux')},'maps':[(r['name'],r['geometry']) for r in bank],'student':file_hash(HERE/args.model) if args.model else None})
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.model,False)) as pool:
        for i,_ in enumerate(pool.map(collect_job,[(r,folder,i) for i,r in enumerate(bank)]),1):
            if i%50==0: print('maps',i,flush=True)

def fit(args):
    import torch.nn.functional as F
    torch.set_num_threads(2); torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    parts={k:[] for k in ('x','legal','q','sign')}; geom=[]
    for prefix in args.folder.split(','):
        for f in sorted((HERE/prefix).glob('*.npz')):
            with np.load(f) as a:
                if 'x' in a:
                    geom.append(str(a['geometry']));
                    for k in parts: parts[k].append(a[k])
    dev='cuda' if torch.cuda.is_available() else 'cpu'; t={k:torch.from_numpy(np.concatenate(v)).to(dev) for k,v in parts.items()}; del parts
    n,_,width=t['x'].shape; mask=t['legal']; q=t['q']; v=q<tutor.INF; b=v&(q==q.min(1,keepdim=True).values)
    good=b.any(1); danger=(mask&~v).any(1)&good; hard=(t['x'][:,0:8,4:6].amax(1).amin(1)<.4)&good
    groups=[torch.where(g)[0] for g in [good,danger,hard]]
    net=Net(width).to(dev); opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.004); losslog=[]
    for step in range(args.steps):
        ids=torch.cat([g[torch.randint(len(g),(k,),device=dev)] for g,k in zip(groups,(176,48,32))]); m=mask[ids]; z=net(t['x'][ids].float(),m); vi=v[ids]; be=b[ids]; sg=t['sign'][ids].long(); target=be.float()/be.sum(1,keepdim=True)
        logits=z[:,:,0].masked_fill(~m,-1e4); opt_loss=-(logits.log_softmax(1)*target).sum(1).mean()
        v_loss=F.binary_cross_entropy_with_logits(z[:,:,1][m],vi[m].float()); sign_loss=F.cross_entropy(z[:,:,2:8].reshape(-1,8,2,3)[m].reshape(-1,3),sg[m].flatten())
        qrel=(q[ids]-q[ids].min(1,keepdim=True).values).clip(0,20)/5; reg=F.smooth_l1_loss(z[:,:,8][vi],qrel[vi]); loss=opt_loss+.7*v_loss+.9*sign_loss+.2*reg
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),3); opt.step()
        if (step+1)%100==0: losslog.append([step+1,float(loss.detach())]); print(losslog[-1],flush=True)
    target=HERE/args.output; torch.save({'n':width,'draws':args.draws,'state':net.cpu().eval().state_dict()},target)
    write(target.with_suffix('.json'),{'maps':len(geom),'unique_geometries':len(set(geom)),'states':n,'groups':[len(g) for g in groups],'seed':args.seed,'loss':losslog,'sha256':file_hash(target),'input_folders':args.folder,'steps':args.steps})

def drive(r):
    env=Environment(student.level(r),health_period=2); prev=(None,None); LATE.reset(); actions=[]; switch=None; efirst=[None,None]; cache={}
    while env.status is Status.RUNNING:
        v=env.view
        if cp.complete(v.memory):
            if switch is None: switch=env.steps
            k=(v,prev)
            if k in cache: a=cache[k]
            else:
                feat,legal=LATE.late.directions(v); a=int(np.where(legal,feat@LATE.linear,-1e12).argmax()); cache[k]=a
        else:
            a=int(AGENT.scores(v,prev).argmax())
        actions.append(str(a)); prev=v.fuel_distance,v.repair_distance; env.step(MOVES[a]); assert env.moved
        for k,value in enumerate((env.refuels,env.repairs)):
            if value and efirst[k] is None: efirst[k]=env.steps
    return dict(name=r['name'],geometry=r['geometry'],tier=r['tier'],outcome=env.status.name,actions=''.join(actions),steps=env.steps,first=efirst,switch=switch,final=[env.fuel,env.health],position=env.position,refuels=env.refuels,repairs=env.repairs)

def evaluate(args):
    bank=rows('dev') if args.bank=='dev' else train_rows(2400,args.seed)[args.start:args.start+args.maps]
    result=[]; folder=HERE/args.output; folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.model,True)) as pool:
        for r in pool.map(drive,bank):
            result.append(r); write(folder/(r['name']+'.json'),r)
            if len(result)%10==0: print(len(result),sum(x['outcome']=='SUCCESS' for x in result),flush=True)
    counts=Counter(r['outcome'] for r in result); summary=dict(bank=args.bank,size=len(result),outcomes=counts,switch=sum(r['switch'] is not None for r in result),first_f=sum(r['refuels']>0 for r in result),both=sum(r['refuels']>0 and r['repairs']>0 for r in result),early_or_win=sum(r['switch'] is not None or r['outcome']=='SUCCESS' for r in result),model=file_hash(HERE/args.model),late=file_hash(INCUMBENT));write(folder/'summary.json',summary); print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['collect','fit','evaluate','augment']); p.add_argument('--folder',default='samples1'); p.add_argument('--maps',type=int,default=800); p.add_argument('--start',type=int,default=0); p.add_argument('--seed',type=int,default=271126); p.add_argument('--steps',type=int,default=1000); p.add_argument('--workers',type=int,default=3); p.add_argument('--draws',type=int,default=0); p.add_argument('--model');p.add_argument('--output',default='sensor.pt');p.add_argument('--bank',choices=['dev','train'],default='dev'); args=p.parse_args(); globals()[args.action](args)
