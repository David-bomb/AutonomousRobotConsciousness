"""H-12. A pre-student, model-free verification of all decisions, including refusals.
Reconstruct corridor cells by growing from remaining stations instead of enumerating components.
"""
from scope112 import *
import collections
import servicerules112 as service,walkproof112 as phy,sideorigin112 as origin
HERE=Path(__file__);OUT=X/'checks/corridor-pilot'/digest(HERE)[:10]
def narrow(a,record):
    p=a.a;keep={p}
    for c in record['commands']:
        q=a.moves(p)[int(c)]
        if p%a.p!=q%a.p and p//a.p!=q//a.p:
            keep.update([p//a.p*a.p+q%a.p,q//a.p*a.p+p%a.p])
        p=q;keep.add(p)
    require(p==a.b and record['success'] and all(a.map[i]!='#'for i in keep),'invalid witness')
    work=[i for i,k in enumerate(a.map)if k in 'FR' and i not in keep]
    keep.update(work)
    while work:
        i=work.pop()
        for j in [i+1,i-1,i+a.p,i-a.p]:
            if j not in keep and a.map[j]!='#':keep.add(j);work.append(j)
    return [''.join(c if (i+1)*a.p+j+1 in keep else '#'for j,c in enumerate(s))for i,s in enumerate(a.row['grid'])]
def split(a,b,one,two):
    x,y=a.a,b.a
    for i,(u,v)in enumerate(zip(one['commands'],two['commands'])):
        if u!=v:return i
        x=a.moves(x)[int(u)];y=b.moves(y)[int(v)]
        if x!=y or (i+1==one['steps'])!=(i+1==two['steps']):break
    return None
def inputs(mode):
    arch=mode=='archive';r=service.SIDE if arch else X/('side'if mode=='live'else'native-direct')
    arms=['hist']if arch else ['A','B']
    if arch:
        rows=read(origin.stock.CASES)['native']
        pool=origin.old()[0]
    else:
        m=[origin.stock.bundle(origin.stock.LAYOUT,s)for s in arms]
        o=[origin.stock.bundle(origin.stock.INVENTORY,s)for s in arms]
        require(m[0]==m[1]and o[0]==o[1],'matched inputs')
        rows=m[0][0]['family']['native'];pool=o[0][0]['best']
    basic={c['task_id']:c for c in rows}
    require(len(rows)==len(basic)==960 and set(pool)<=set(basic)and
        all(sha(pack([x['grid'],x['fuel'],x['health']]))==k for k,x in basic.items()),'native')
    done=read(r/arms[0]/'done.json')
    require(done['registration']==digest(r/'registration.json'),'registration')
    for s in arms:
        require(read(r/s/'done.json')==done and digest(r/s/'result.json')==done['result'],'closed decision')
        if not arch:require(read(r/'sync'/s/'complete.json')==done,'pair identity')
    if done['gate']:require(read(r/'verified.json')==done,'accepted')
    else:require((r/'STOP').is_file() and not (r/'verified.json').exists(),'stop')
    labels=read(r/arms[0]/'result.json')
    require(labels['cases'].keys()==pool.keys(),'all winners')
    return r,arms,basic,pool,done,labels
def review(mode):
    require(mode in ('archive','live','direct'),'source')
    service.check()
    require(digest(origin.stock.CASES)=='de3662ad388af196c493e6ebf2e8d51c5e0527d5ee32081e6e5ae178ef6b73e5','training authority')
    premise=read(service.SIDE/'eligibility.json');pilot=set(premise['pilot']);allowed=set(premise['shapes'])
    root,arms,basic,pool,done,labels=inputs(mode)
    parents=[];deferred=[];index={};groups=collections.defaultdict(collections.Counter);visits=collections.Counter()
    def audit(a,r,dist):
        phy.audit(a,r,dist)
        visits.update(rides=1,commands=len(r['commands']),wins=int(r['success']))
    for k,info in sorted(pool.items()):
        for s in arms:
            p=root/s/'tasks'/(k+'.json')
            require(digest(p)==labels['cases'][k],'case')
        c=read(p);row=basic[k];family=row['family']
        line=info['record'];a=service.Arena(row);d=a.distance();paths=(d,a.least(d));audit(a,line,paths)
        g=narrow(a,line);ch=service.shape(g);approved=ch in allowed
        t=groups[family];t.update(winners=1,pilot_available=int(k in pilot),geometries=int(approved))
        z=dict(pilot=k in pilot,approved=approved,shape=ch,family=family,source=info['source'],witness=sha(pack(line)))
        index[k]=z
        if not approved:
            deferred.append(k)
            if mode!='direct':
                require(c==dict(parent=k,narrow_geometry=ch,withheld=True)and
                   not any((root/s/'tasks'/(k+'.npz')).exists()for s in arms),'unauthorized sample')
                z['action']='withheld';continue
            require(c['method']=='native-first-only'and c['route']==z['witness']and c['withheld_geometry']==ch,'substitution')
        original=c['original'];audit(a,original,paths)
        if approved:
            require(c['narrow_geometry']==ch and c['parent']==k and not c['collision'],'wrong corridor')
            b=service.Arena(dict(row,grid=g,name=row['name']+'-side-tight',geometry=ch))
            e=b.distance();real=b.least(e)
            require(c['feasible']==[paths[1],real],'physical lengths')
            audit(b,c['narrow'],(e,real))
            other=c['narrow']
        else:b=a;other=line
        fork=split(a,b,original,other)
        require(c['step']==fork,'wrong fork')
        alt=c.get('counterfactual')
        require((fork is None)==(alt is None),'fork target')
        z['step']=fork
        if alt is None:
            require('file'not in c,'no fork label');z['action']='unchanged';continue
        audit(a,alt,paths)
        cmd=alt['commands'];base=original['commands']
        require(cmd[:fork]==base[:fork]and cmd[fork]==other['commands'][fork]!=base[fork],'prefix decision')
        if alt['success']==original['success']:
            require('file'not in c,'tie label');z['action']='tie';continue
        helpful=bool(alt['success']);u,v=(cmd,base) if helpful else (base,cmd)
        require(c['helpful']==helpful and c['winner']==int(u[fork])and c['loser']==int(v[fork]),'action pair')
        for s in arms:require(digest(root/s/'tasks'/(k+'.npz'))==c['file'],'decision examples')
        parents.append(dict(task=k,step=fork,family=family,helpful=helpful))
        z['action']='helpful' if helpful else 'protective'
        t[z['action']]+=1
    require(parents==labels['parents']and deferred==labels['withheld'],'admission record')
    helpful={v['task']for v in parents if v['helpful']}
    families=sorted({basic[k]['family']for k in helpful})
    support=pilot&set(pool);withheld=set(deferred)
    summary=dict(winners=len(pool),total_pilot=len(pilot),unreached_pilot=len(pilot-set(pool)),deferred=len(deferred),
        deferred_pilot=len(support&withheld),eligible_pilot=len(support-withheld),helpful=len(helpful),outside=len(helpful-pilot),
        protective=len(parents)-len(helpful),families=len(families))
    gate=summary['helpful']>=45 and summary['outside']>=15 and summary['protective']>=8 and summary['families']>=6
    require(gate==done['gate'] and len(families)==done['families']and len(helpful-pilot)==done['extension'],'thresholds')
    if mode=='archive':require((len(pool),len(helpful),len(parents),len(deferred))==(771,70,82,0),'reference')
    base=OUT/mode
    proof=dict(code=digest(HERE),control=digest(service.SIDE/'eligibility.json'),registration=done['registration'],result=done['result'],
        detail=save(base/'cases.json',index),counts=summary,group=groups,physics=visits,helpful_families=families,gate=gate,
        pilot_without_witness=sorted(pilot-set(pool)),pilot_without_certificate=sorted(support&withheld),
        interpretation='Only the native arm is replayed for withheld geometries. Direct diagnostics retain the original withheld set. Counts and geometry are not permission for an excluded panel.')
    save(base/'verified.json',proof);print(name(base),gate,summary,visits,flush=True)
if __name__=='__main__':review(sys.argv[1])
