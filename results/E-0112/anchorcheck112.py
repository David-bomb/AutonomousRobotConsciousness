"""H-31. Verify both registered anchors without adding a single policy rollout."""
from scope112 import *
import cutlist112
import anchorcopy112 as source,anchorcontrol112 as program,anchorstep112 as diagnosis
import sources112 as s,census112 as census,collections,zlib
HERE=Path(__file__);BASE=X/'checks/anchor-census'/digest(HERE)[:10]
def first_difference(x,y):
    head=0;task=None;action=None
    for g,h in zip(x,y):
        if (g['task'],g['kind'])!=(h['task'],h['kind']):
            if task is None:task=dict(group=g['group'],old=g['task'],corrected=h['task'])
            if action is not None:break
            continue
        if task is None:head+=1
        if action is not None:continue
        for j,(r,t) in enumerate(zip(g['rides'],h['rides'],strict=True)):
            if r['commands']==t['commands']:continue
            i=next(i for i,(l,k)in enumerate(zip(r['commands'],t['commands']))if l!=k)
            action=dict(group=g['group'],task=g['task'],ride=j,step=i+1,old=r['commands'][i],corrected=t['commands'][i],
                before=sha(t['commands'][:i].encode()),same_order_so_far=task is None)
            break
    return dict(same_task_prefix=head,first_new_task=task,first_action_same_task=action)
def branch(root,key,expect,shared):
    reg=read(root/'registration.json');identity=digest(root/'registration.json')
    ref=read(X/'resolved.json')['registrations'][key]
    record=census.validate(root,key,ref)
    maps,donors,labels,basis=shared
    require(reg['spec']['basis']==basis,'basis')
    plan=reg['spec']['programs'][key];q,rows=s.configure(plan[0],maps,labels)
    prior=None;prefix=b'';previous=donors['grpo'][0];groups=[];account=collections.Counter();cuts={}
    for i,c in enumerate(plan):
        n=c['budget'];tag=s.tag(key,n)
        a,b=[s.verified_end(root,arm,key,n)for arm in 'AB']
        m,st,tape,guard=a
        require(m['semantic']==b[0]['semantic']==record['cuts'][str(n)]['key']and b[2]==tape and
               s.fingerprint(st)==s.fingerprint(b[1]),'published states')
        ident=m['identity']
        require(ident['registration']==identity and ident['parent']==previous and ident['config']==c and
               ident['prefix']==sha(prefix)and tape.startswith(prefix),'input and registration')
        sel=s.selections(labels,rows,groups,prior)
        require(sel==read(root/'A/selection'/(tag+'.json'))==read(root/'B/selection'/(tag+'.json')) and
                ident['options']['selection']==sha(pack(sel)),'reconstructed selection')
        s.choose(q,c,sel)
        for line in tape[len(prefix):].splitlines():
            g=json.loads(line);groups.append(g)
            task,k=q.next()
            require((task,k,q.i)==(g['task'],g['kind'],g['group']),'order')
            if hasattr(q,'observe_group'):q.observe_group(k,g['wins'],4)
            if g['wins']!=4:q.weak.add(task)
            count=0
            for ride in g['rides']:
                world=s.course.CourseRide(rows[task])
                for j,u in enumerate(ride['commands'],1):
                    require(world.step(int(u))[1]==(j==ride['steps']),'physical terminal')
                require(world.record()==ride,'record')
                count+=ride['steps']
            require(g['applied']==2*((count+47)//48) and not g['pending'],'minibatches')
            account.update(groups=1,updates=g['applied'],nonzero=sum(x>0 for x in g['norms']),commands=count,
                no_adv=int(not any(g['adv'])),no_adv_with_grad=int(not any(g['adv']) and any(g['norms'])),wins=g['wins'])
        require(s.fingerprint(s.tensor_tree(s.qstate(q)))==m['parts']['queue'],'queue')
        require(all(m['end'][w]==account[w] for w in ('commands','groups','updates')),'budget')
        if not i:
            require(guard['probe']==expect['first'] and groups[0]['norms']==expect['norms']and
                    sha(pack(groups[0]['rides']))==expect['group'],'first update')
        if i+1<len(plan):
            file=root/'A/calibration'/(tag+'.z')
            require(dict(actions=digest(file))==dict(actions=digest(root/'B/calibration'/(tag+'.z')))==
                    read(root/'sync/A'/(tag+'-screen.json'))==read(root/'sync/B'/(tag+'-screen.json')),'screen')
            if root==s.SIB:
                for arm in 'AB':
                    for area in [root/arm/'calibration'/(tag+'.z'),root/'sync'/arm/(tag+'-screen.json')]:
                        token=save(BASE/'reselection'/arm/area.name,area.read_bytes())
                        require(token==digest(area),'retain calibration')
            prior=json.loads(zlib.decompress(file.read_bytes()))
            require(len(prior)==720,'screen size')
        cuts[str(n)]=dict(total=dict(account),key=m['semantic'],weights=m['weights'],eligible=len(sel['eligible']),eligible_sha=sha(pack(sel)))
        previous=m['semantic'];prefix=tape
    return groups,dict(registration=identity,cuts=cuts,check=save(BASE/root.name/(key+'.json'),record))
def main(mode):
    source.check('check')
    s.torch.set_num_threads(1);s.custom_recent()
    source_runs=read(diagnosis.ROOT/'verified.json')['runs']
    basis=s.payload(s.SIB,'A')
    require(basis[-1]==s.payload(s.SIB,'B')[-1],'paired parents')
    result={}
    for k in sorted(source_runs):
        old,left=branch(s.SIB,k,source_runs[k]['old'],basis)
        row=dict(old=left)
        if mode=='compare':
            new,right=branch(program.DEST,k,source_runs[k]['both'],basis)
            row.update(new=right,changed=first_difference(old,new))
        else:require(mode=='baseline','mode')
        result[k]=row
        print(k,row.get('changed','baseline'),left['cuts']['262144']['total'],row.get('new',{}).get('cuts',{}).get('262144',{}).get('total'),flush=True)
    save(BASE/(mode+'.json'),dict(script=digest(HERE),first=digest(diagnosis.ROOT/'verified.json'),
       runs=result,mode=mode,unit='commands up to the end of the last group, actual Adam updates, no dev evaluation'))
    print(name(BASE))
if __name__=='__main__':main(sys.argv[1])
