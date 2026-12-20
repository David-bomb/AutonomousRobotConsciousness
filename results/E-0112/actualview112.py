"""M-35. Verify station positions from the actual environment at reset and in stored prefixes."""
from scope112 import *
import cutlist112
import devproof112 as dev,loops112 as loops,policy_impl as encoder
import numpy as np,math,collections,dataclasses
ENTRY=Path(__file__);BASE=X/'checks/station-knowledge'/digest(ENTRY)[:10]
PRIOR=X/'checks/llds-transfer-paths/3b7bbe9cbc/W1';HOME=X/'checks/llds-transfer-fit/0e8ccf81c9/offline/W1'
SYMS='?#.ABFR'
def ranges(g,i):
    q=collections.deque([(i,0)]);seen={i};d={}
    while q and len(d)<2:
        t,n=q.popleft()
        if g.map[t]in'FR':d.setdefault(g.map[t],n)
        for v in g.moves(t):
            if v not in seen:seen.add(v);q.append((v,n+1))
    return [d.get(k)for k in 'FR']
def observation(sim,g,trace):
    v=sim.view();grid=g.row['grid'];x,y=v.position
    require(not hasattr(v,'fuel') and not hasattr(v,'health')and trace[-1]==(x,y),'hidden')
    cells,geo,values=encoder.encode(v)
    active=loops.observation(v)
    require(all(np.array_equal(a,b)for a,b in zip(active,(cells,geo,values),strict=True)),'training encoder')
    require(geo==(x,y,x+v.dx,y+v.dy,g.w,g.h),'geometry')
    site={k:[] for k in 'FR'}
    revealed={(a+i,b+j)for a,b in trace for i in (-1,0,1)for j in (-1,0,1)}
    for j,line in enumerate(grid):
        for i,k in enumerate(line):
            if k in site:site[k].append([i,j])
            expect=('.' if k=='A' else k) if k in site or (i,j)in revealed else '?'
            require(v.memory[j][i]==expect and int(cells[j,i])==SYMS.index(expect)+1,'memory code '+g.row['name'])
    c=(y+1)*g.p+(x+1)
    window=tuple(''.join(grid[j][i].replace('A','.') if 0<=i<g.w and 0<=j<g.h else '#'
                         for i in (x-1,x,x+1))for j in (y-1,y,y+1))
    require(window==tuple(v.window),'actual window')
    coded=np.array([SYMS.index(k)for k in ''.join(window)])
    require(np.array_equal(np.eye(7,dtype=np.float32)[coded].ravel(),values[8:71]),'one hot')
    dist=ranges(g,c)
    require([v.fuel_distance,v.repair_distance]==dist,'shortest to stations')
    scale=[a for d in dist for a in ([0.,0.]if d is None else [math.log1p(d)/math.log1p(g.n),1.])]
    require(np.allclose(values[4:8],scale,rtol=0,atol=1e-7),'four numbers')
    u=sim.env.view
    clone=type(v).observe(dataclasses.replace(u,fuel=(u.fuel+17)%101,health=(u.health+29)%101))
    require(clone==v and loops.key(v)==loops.key(clone),'hidden controls')
    near={k:sum(line.count(k)for line in window)for k in 'FR'}
    return dict(pos=list(v.position),stations=site,window=list(window),local=near,nearest=dist,
       can_step={k:any(t!=c and g.map[t]==k for t in g.moves(c))for k in 'FR'},tensor=sha(cells.tobytes()),hidden_equal=True)
def main():
    loops.torch.set_num_threads(1)
    registered=read(X/'early/registration.json')['code']
    src=[D/'maze'/v for v in ('interface.py','memory.py','environment.py','grid.py','levels.py')]+[e(18)/'policy.py',e(94)/'policy_impl.py',e(94)/'episodes.py']
    require(Path(encoder.__file__)==src[-2] and all(digest(f)==registered[name(f)]for f in src),'bound encoder')
    proof=read(PRIOR/'verified.json')
    gp=dev.panel();rawdev={r['name']:r for r in loops.course.assess_rows('dev')}
    require(set(rawdev)==set(gp),'dev scope')
    gt=dev.rules.curriculum()['family']['native']
    require(len(gt)==960 and len({v['task_id']for v in gt})==len(gt),'train scope')
    files=[*src,ENTRY,Path(cutlist112.__file__),Path(dev.__file__),Path(loops.__file__),X/'layout/verified.json',X/'early/registration.json',
        dev.OUT/'panel.json',PRIOR/'verified.json',X/'llpaths112.py',HOME/'verified.json',X/'cross/W1/verified.json']
    cfg=save(BASE/'registration.json',dict(inputs={name(q):digest(q)for q in files},
        method='No policy inference. Actual starting view of train and E-0018 dev. Existing common command prefixes only.'))
    results={}
    for role,rows in [('train',gt),('dev',list(rawdev.values()))]:
        info={};s=collections.Counter()
        for i,r in enumerate(rows):
            title=r['name'];sim=loops.course.CourseRide(r);v=sim.view()
            g=gp[title]if role=='dev'else dev.rules.Arena(r)
            first=observation(sim,g,[v.position]);info[title]=first
            s.update(maps=1)
            for k,dist in zip('FR',first['nearest']):
                m=len(first['stations'][k]);a=first['local'][k]
                s.update({k+'_sites':m,k+'_outside':m-a,k+'_none_local':int(m>0 and not a),k+'_range':int(dist is not None),
                          k+'_unknown_range_present':int(dist is None and m>0)})
        require(len(info)==len(rows),'unique')
        results[role]=dict(totals=s,observations=save(BASE/(role+'.json'),info))
        print(role,dict(s),flush=True)
    lost={}
    for k,h in proof['results'].items():
        f=PRIOR/(k+'.json');require(digest(f)==h,'prefix record')
        item=read(f);delta=item['differences']['old-new']['changed']
        seen=[]
        for role,root in [('old',X/'cross/W1'),('new',HOME)]:
            p=root/'A'/('W1-'+k)/'dev.json'
            require(digest(p)==item['scores'][role]['scores']['report']['tape'],'existing dev')
            seen.append({v['name']:v for v in read(p)})
        for title,case in delta.items():
            n=case['inputs']['first'];u,v=[a[title]['commands']for a in seen]
            require(u[:n-1]==v[:n-1]and u[n-1]!=v[n-1],'common prefix')
            sim=loops.course.CourseRide(rawdev[title]);trace=[sim.view().position]
            for action in u[:n-1]:
                require(not sim.step(int(action))[1],'prior end');trace.append(sim.view().position)
            r=observation(sim,gp[title],trace)
            require(r['window']==case['inputs']['window'] and r['pos']==case['inputs']['position']and
                    r['nearest']==[case['inputs']['fuel_distance'],case['inputs']['repair_distance']],'reported observations')
            lost[k]=dict(name=title,observation=r,step=n,actions=[int(u[n-1]),int(v[n-1])])
            print(k,title,n,r['nearest'],r['local'],r['can_step'],flush=True)
    require(len(lost)==3,'all cases')
    print(name(BASE),save(BASE/'verified.json',dict(registration=cfg,resets=results,first_changes=lost)))
if __name__=='__main__':main()
