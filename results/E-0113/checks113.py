"""Isolated train-only controls. No dev measurement. Discard all diagnostic weights."""
from __future__ import annotations
import ast
import math
import random
import sys
import time
from dataclasses import fields
import scope113 as s

SPLIT_SHA = '24d5f1fc00f6dc9ea0a92331bbc07e64112ae16b49d4a88a35552f787bbc6b44'
SEED = 11300
FILES = ('corpus113','navigator113','lessons113','grpo113','checks113')


def plan():
    return dict(code=s.sources(*FILES),parents=s.BASE_CODE,split=SPLIT_SHA,
                sha=s.TRAIN_SHA,seed=SEED,tests='D4, mask, input, services, reward, derivatives, physically replayed GRPO',
                conditions=dict(cuda=True,groups=16,width=8,epochs=2,batch=96,temperature=.7,lr=.001),
                policy_selection=False,dev=False)


def synthetic():
    from maze.environment import Environment
    from maze.levels import Level
    from maze.interface import Move
    from policy import BlindView
    from lessons113 import Ride, Task, penalty
    from navigator113 import encode
    import numpy as np
    s.check(tuple(t.name for t in fields(BlindView)) ==
            ('memory','window','position','dx','dy','fuel_distance','repair_distance','last_move','moved'),
            'hidden variable')
    def layout(grid,stocks):
        return Level.parse('check\n'+stocks+'\n'+'\n'.join(grid))
    grid=['A...F.','..#...','...R.B']
    levels = [layout(grid,v) for v in ('3 3','90 78')]
    envs = [Environment(level)for level in levels]
    views=[]
    for action in (None,Move.WEST,Move.EAST):
        if action is not None:
            for env in envs:
                env.step(action)
        a,b = (BlindView.observe(env.view)for env in envs)
        s.check(a==b and all(np.array_equal(v,w)for v,w in zip(encode(a),encode(b),strict=True)),
                'stocks changed input')
        views.extend((a,b))
    try:
        encode(envs[0].view)
    except TypeError:
        pass
    else:
        raise ValueError('raw Observation accepted')
    s.check(views[0].memory[0][4]=='F' and views[0].memory[2][3]=='R' and
            views[0].memory[0][2]=='?' and views[0].window[0]=='###', 'knowledge')
    scenarios = [
        (['AB','..'],'1 1',[1],'SUCCESS',1),
        (['AB','..'],'1 2',[3],'EMPTY',1),
        (['AB','..'],'7 1',[0,0],'BROKEN',1),
        (['A#','.B'],'5 5',[5,2,1],'SUCCESS',2),
        (['AF.B'],'1 8',[1,1,1],'SUCCESS',3),
        (['A.RB'],'6 1',[1,1,1],'SUCCESS',3),
        (['AFRB'],'1 1',[1,1,1],'SUCCESS',3)]
    outcomes=[]
    for g,stock,actions,dest,short in scenarios:
        level=layout(g,stock)
        ride=Ride(None,Task('check','check',level,short,short),exact=True)
        for a in actions:
            ride.step(a)
            views.append(ride.view())
        record=ride.record()
        s.check(record['status']==dest and record['actual_return']==
                (1-penalty(len(actions),short) if dest=='SUCCESS' else 0.),'terminal reward')
        if g[0]=='A#':
            s.check(record['bumps']==1 and record['actual_return']<1., 'blocked corner')
        outcomes.append(record['status'])
    level=layout(['AFRB'],'10 10')
    limit=Ride(None,Task('check','check',level,3,3),exact=True)
    for j in range(limit.env.limit):
        limit.step(1 if j==0 or j%2 else 3)
    s.check(limit.record()['status']=='LIMIT' and limit.record()['actual_return']==0.,'limit')
    s.check(any(v.fuel_distance==0 for v in views) and any(v.fuel_distance is None for v in views),
            'distance zero vs unavailable')
    # Independent source of the earlier piecewise function. Parse the trusted, hashed
    # definition only; importing its CLI would accidentally admit legacy panel loaders.
    module=ast.parse((s.R/'E-0096/open_field.py').read_text(encoding='utf-8-sig'))
    scope={'math':math}
    for t in module.body:
        if (isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name)and t.targets[0].id in {'CAP','SCALE'}
                or isinstance(t,ast.FunctionDef)and t.name=='excess_penalty'):
            exec(compile(ast.Module(body=[t],type_ignores=[]),'open_field.py','exec'),scope)
    count=0
    for length in (1,2,3,7,10,20,101):
        for attempts in range(length,5*length+22):
            s.check(abs(penalty(attempts,length)-scope['excess_penalty'](attempts,length))<1e-13, 'penalty')
            count+=1
    return views,dict(outcomes=outcomes+['LIMIT'],values=count)


def symmetry(net,views):
    import torch
    from navigator113 import encode, batch, MOVES, OFFSETS
    from policy import BlindView
    def transform(v,i):
        def grid(rows):
            for _ in range(i%4):
                rows=tuple(map(''.join,zip(*rows[::-1])))
            return rows[::-1] if i>=4 else rows
        def vec(x,y):
            for _ in range(i%4):
                x,y=-y,x
            return (x,-y if i>=4 else y)
        x,y=v.position
        w,h=len(v.memory[0]),len(v.memory)
        for _ in range(i%4):
            x,y=h-1-y,x
            w,h=h,w
        ids=[OFFSETS.index(vec(*p))for p in OFFSETS]
        prev=None if v.last_move is None else MOVES[ids[MOVES.index(v.last_move)]]
        return (BlindView(grid(v.memory),grid(v.window),(x,h-1-y if i>=4 else y),*vec(v.dx,v.dy),
                         v.fuel_distance,v.repair_distance,prev,v.moved),ids)
    maximum=0.
    winners=ties=flips=0
    with torch.no_grad():
        for pos in range(0,len(views),16):
            tagged=[transform(v,i)for v in views[pos:pos+16]for i in range(8)]
            a=batch([encode(v) for v,_ in tagged])
            z=net(*a)
            image,mask=net.features(*a[:2])
            s.check(bool(torch.isfinite(z).all())and not bool(image.masked_select(~mask).count_nonzero()),
                    'mask or finite')
            s.check(torch.equal(z,net(*a)), 'nondeterministic forward')
            indices=torch.tensor([k for _,k in tagged],dtype=torch.long,device='cuda')
            aligned=z.gather(1,indices).reshape(-1,8,8)
            high=aligned[:,0,:].topk(2,1).values
            gap=high[:,0]-high[:,1]
            delta=(aligned-aligned[:,:1,:]).abs().max().item()
            maximum=max(maximum,delta)
            winners+=len(tagged)
            argmax=z.argmax(1)
            wanted=indices.gather(1,argmax.reshape(-1,8)[:,:1].expand(-1,8).reshape(-1,1)).squeeze(1)
            different=(argmax!=wanted).reshape(-1,8)
            flips+=int(different.sum())
            ties+=int((gap<=2e-5).sum())
            s.check(delta<1e-5 and not bool(different[gap>2e-5].any()), 'asymmetric policy')
    return dict(inputs=len(views),transforms=winners,max_abs=maximum,near_ties=ties,changed_argmax=flips)


def loss_check():
    import torch
    import grpo113 as g
    import numpy as np
    adv=g.advantages([[0.,0.,1.,1.],[.93]*4])
    s.check(np.allclose(adv[0],[-.5/.5001]*2+[.5/.5001]*2) and np.max(abs(adv[1]))==0.,'advantage')
    current=torch.tensor([1.,1.,1.5,.5],device='cuda').log().requires_grad_()
    w=torch.tensor([1.,2.,1.,1.],device='cuda')
    loss,clip=g.objective(current,torch.zeros_like(current),torch.tensor([1.,-1.,1.,-1.],device='cuda'),w)
    loss.backward()
    s.check(abs(loss.item()-.15)<1e-6 and clip.item()==.5 and
            torch.allclose(current.grad,torch.tensor([-.25,.5,0.,0.],device='cuda')),'objective direction')
    return dict(loss=loss.item(),clip=clip.item(),gradient=current.grad.tolist())


def check_all():
    from corpus113 import bank
    from navigator113 import Navigator
    import grpo113 as g
    from lessons113 import Map,Ride,replay
    import numpy as np
    import torch
    import random
    import route_length
    import policy
    s.check(s.native(s.Path(policy.__file__))==s.R/'E-0018/policy.py' and
            s.native(s.Path(route_length.__file__))==s.R/'E-0101/route_length.py','module identity')
    profile=s.setup(SEED)
    maps=[Map(r)for r in bank('learn')]
    views,cases=synthetic()
    low,high=min(maps,key=lambda m:sum(map(len,m.posts.values()))),max(maps,key=lambda m:sum(map(len,m.posts.values())))
    rng=random.Random(SEED+1)
    views.extend(Ride(m,m.task()).view()for m in (low,high))
    s.check(not low.posts['F'] and not low.posts['R']and sum(map(len,high.posts.values()))==18,'site range')
    tasks=[]
    for i in range(16):
        m=maps[i]
        if i<8:
            t=m.short(rng,1,0)
        elif i<12:
            t=m.short(rng,i-6,1)
        else:
            for m in maps[i:]:
                t=m.service(rng,'FR'[i%2],1+(i>=14),3,i%8)
                if t:
                    break
            s.check(t is not None,'service control')
        tasks.append((m,t))
    actions=0
    for m,t in tasks:
        s.check(m.restore(t.record())==t and
                route_length.shortest_finish(t.level,8*len(t.level.grid)*len(t.level.grid[0]),2)==t.length,
                'excess reference')
        x=Ride(m,t)
        y=Ride(None,t,exact=True)
        while True:
            s.check(x.view()==y.view(),'different observation')
            views.append(x.view())
            a=rng.randrange(8)
            actions+=1
            end=x.step(a)
            s.check(end==y.step(a) and x.env.view==y.env.view,'different physics')
            if end:
                break
        s.check(x.record()==y.record(),'different outcome')
    net=Navigator().cuda().eval()
    loss=loss_check()
    before=symmetry(net,views)
    initial=[p.detach().clone()for p in net.parameters()]
    optim=torch.optim.Adam(net.parameters(),lr=.001)
    paths,groups=g.collect(net,tasks,8,np.random.default_rng(SEED+2),.7)
    for (m,t),group in zip(tasks,groups,strict=True):
        for r in group['rides']:
            replay(t,r)
    stats=g.update(net.train(),optim,paths,groups,.7,96,2,random.Random(SEED+3))
    change=[float((a-b.detach()).abs().max()) for a,b in zip(initial,net.parameters(),strict=True)]
    s.check(min(change)>0 and stats['nonzero']>0 and s.READS=={s.TRAIN},'CUDA update or source guard')
    after=symmetry(net.eval(),views)
    return dict(physics=cases,device=profile,before=before,after=after,parameters=sum(p.numel()for p in net.parameters()),
                delta=change,loss=loss,training=stats,scored=g.summary([r for v in groups for r in v['rides']]),
                traces=groups,actions_for_environment_check=actions)


if __name__=='__main__':
    s.install('test')
    args=sys.argv[1:]
    config=plan()
    directory=s.HERE/'checks'/s.sha(s.pack(config))[:14]
    s.check(s.digest(s.HERE/'design/split.json')==SPLIT_SHA,'wrong split')
    if args==['register']:
        print(directory.name,s.ticket(directory/'registration.json',config))
    elif len(args)==2 and args[0]=='run':
        s.check(s.digest(directory/'registration.json')==args[1]==s.sha(s.pack(config)),'changed registration')
        s.ticket(directory/'start.json',dict(registration=args[1],utc=s.utc()))
        result=check_all()
        s.check(plan()==config,'code changed')
        print(s.put(directory/'verified.json',dict(**result,registration=args[1],utc=s.utc())))
        print({k:v for k,v in result.items() if k not in ('traces','delta')})
    else:
        raise ValueError('mode')
