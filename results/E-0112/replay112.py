"""W28/A26: materialize each issued trajectory on eight symmetries; verify every terminal transition."""
from sources112 import *
import history112,itertools
import policy_impl
PACKED=X/'experience'
OLD=X/'historical-experience'
PKG=COURSE_CODE+hash_code('sources','materials','replay','history')+[F/'achieved_inventory.py',F/'endpoint_data.py',e(106)/'material106.py',Path(policy_impl.__file__)]
registered('rotation_probe.py','action_map',GEOM)
def cutoffs():
    first=read(F/'native-exposure/snapshot-list.json')['cutoffs']
    j=read(X/'resolved.json')['registrations']
    rows=[]
    for rec in first:
        p=Path(rec['summary']);a=p.parent.parent.name;n=int(p.parent.name)
        require(j[a]['early'] and j[a]['cutoff']==n,'native cutoff')
        rows.append([a,n])
    require(len(rows)==len(set(t for t,n in rows))==84,'number of sources')
    return rows
def procedure():
    src=read(F/'achieved-goals/inventory-registration.json')
    require(src['source']==FAM+'-r2' and src['script']==digest(F/'achieved_inventory.py'),'goals')
    return dict(order=cutoffs(),goals={k:src[k] for k in ('script','source','bands','native')},
        select='earliest registered branch, min(steps, commands) with first observed tie',
        exposure='only first quartet on each native task',orientation='mirror outer, turn inner, full physical replay')
def assemble(native,how,stream):
    ns=history112.fns()
    def training_only(p):
        require(p==F/'achieved-goals/inventory-registration.json','goal provenance')
        return how['goals']
    ns['read']=training_only
    sources={};counts={};seen=set();goals=None
    for a,n in how['order']:
        tape,proof=stream(a,n)
        require(tape[-1]['commands']>=n and (len(tape)==1 or tape[-2]['commands']<n),'cutoff breach')
        hits={r['task'] for r in tape if r['task'] in native}
        seen.update(hits)
        sel=ns['native_choices'](native,(a,tape))
        sources[a]=sel
        counts[a]=dict(parent=proof,groups=len(tape),actual=tape[-1]['commands'],wins=len(sel),seen=len(hits),digest=sha(pack(sel)))
        if a==how['goals']['source']:goals=ns['achieved'](native,tape,course)
    require(goals is not None,'source missing')
    wins=ns['merge'](sources,{})
    return dict(native=wins,goals=goals,seen=sorted(seen),unseen=sorted(native.keys()-seen),counts=counts,
                branches=dict(Counter(r['source_branch'] for r in wins.values())))
def native_input(source):
    table={r['task_id']:r for r in source}
    require(len(table)==len(source)==960,'native training only')
    return table
def unpack_grid(p):
    grid=np.empty((*p.shape[:-1],p.shape[-1]*2),np.uint8)
    grid[...,::2]=p&15;grid[...,1::2]=p>>4
    return grid
def compact(grid):
    require(grid.max()<16,'mask')
    return grid[...,::2]|(grid[...,1::2]<<4)
def transform_one(row,rec,idx,ori,base,strict_native):
    rot,turn=divmod(ori,4)
    t=GEOM['transformed'](row,turn,bool(rot))
    require('train' in t['name'] and shape(t['grid'])==base['geometry'],'training geometry')
    require([t[c] for c in ('fuel','health','family')]==[base[c] for c in ('fuel','health','family')],'resources')
    trans=GEOM['action_map'](turn,bool(rot))
    env=course.CourseRide(t)
    commands=rec['commands']
    for i,command in enumerate(commands,1):
        cells,geo,vec=observation(env.view())
        grid=np.zeros((policy_impl.SIDE,policy_impl.SIDE),dtype=np.uint8)
        grid[:cells.shape[0],:cells.shape[1]]=cells
        action=trans[int(command)]
        yield grid,geo,vec,action,ori,idx,rec['actual_return']
        require(bool(env.step(action)[1])==(i==len(commands)),'early terminal')
    measured=env.record()
    require(measured['status']=='SUCCESS' and measured['actual_return']==rec['actual_return'],'label')
    if strict_native:require(all(measured[k]==rec[k] for k in ('shortest','steps','repairs','refuels','bumps')),'traces')
def arrays(maps,best,native,group,offset,isgoal):
    tags=('grids','geometry','local','action','orientation','task' if isgoal else 'parent','reward')
    types=(np.uint8,np.int16,np.float32,np.uint8,np.uint8,np.int16,np.float32)
    rows={k:[] for k in tags}
    for idx,tid in enumerate(group,offset):
        rec=best[tid];base=native[rec['parent'] if isgoal else tid]
        for ori in range(8):
            for obs in transform_one(maps[tid],rec,idx,ori,base,not isgoal):
                for k,v in zip(tags,obs):rows[k].append(v)
    output={k:np.asarray(rows[k],dt) for k,dt in zip(tags,types)}
    if isgoal:output={'packed_grid':compact(output['grids']),**{k:v for k,v in output.items() if k!='grids'}}
    require(len(output['action'])==8*sum(len(best[t]['commands']) for t in group),'steps')
    return output
def compare_arrays(reference,current):
    with np.load(reference,allow_pickle=False) as z:
        require(z.files==list(current),'fields')
        for k,row in current.items():
            prev=z[k]
            require((prev.shape,prev.dtype)==(row.shape,row.dtype) and prev.tobytes()==row.tobytes(),(str(reference),k))
def pack_bank(root,native,maps,best,goal,old=False):
    key='goal' if goal else 'native'
    d=root/key
    require(best and set(best)<=set(maps),'bank selection')
    held={shape(r['grid']) for r in course.assess_rows('dev')}
    require(not held.intersection(r['geometry'] for r in native.values()),'dev overlap')
    size=32 if goal else 16
    ids=sorted(best)
    layout=[[t,best[t]['parent'] if goal else t,maps[t]['family']] for t in ids]
    if old:
        ref=e(107)/'banks'/(key+'-old')
        require(digest(ref/'manifest.json')==read(e(107)/'packed.json')['banks'][key+'-old']['sha'],'reference')
        rec=read(ref/'manifest.json')
        require(layout==read(ref/'ids.json'),'field order')
    entries=[];total=0
    code=digest(Path(__file__));basis=sha(pack([best,maps]))
    for idx,begin in enumerate(range(0,len(ids),size)):
        group=ids[begin:begin+size]
        entry=d/f'{idx:03}.json';p=d/f'{idx:03}.npz'
        if entry.exists():
            row=read(entry)
            require(row['source']==basis and row['code']==code and row['file']==digest(p),'resume')
        else:
            data=arrays(maps,best,native,group,begin,goal)
            reference=None
            if old:
                saved=ref/f'{idx:02}.npz'
                reference=digest(saved)
                require(rec['shards'][idx]['file']==reference and rec['shards'][idx]['ids']==group,'reference shard')
                compare_arrays(saved,data)
            buf=io.BytesIO();np.savez_compressed(buf,**data)
            row=dict(source=basis,code=code,tasks=group,states=len(data['action']),file=save(p,buf.getvalue()),reference=reference)
            save(entry,row)
        total+=row['states'];entries.append(row)
        if idx%10==0:print(utc(),root.name,key,idx,total,flush=True)
    spec=dict(key=key,source=basis,ordered=layout,shards=entries,states=total,tasks=len(ids),
        parents=len(set(t for _,t,_ in layout)),families=len(set(f for _,_,f in layout)),original_check=old)
    return dict(file=save(d/'bank.json',spec),states=total,original_check=old,tasks=len(ids),parents=spec['parents'])
def make(root,native,source,old=False):
    evidence=save(root/'selected.z',zlib.compress(encode_material(source),5))
    goals=source['goals']
    print(utc(),'coverage',len(source['seen']),goals['covered'],'wins',len(source['native']),len(goals['best']),flush=True)
    if len(source['seen'])!=960 or goals['covered']!=960:
        save(root/'incomplete.json',dict(native=source['unseen'],goals=goals['unseen'],evidence=evidence))
        raise ValueError('full native coverage missing at cutoff')
    maps={r['task_id']:r for v in goals['bank'].values() for r in v}
    require(set(maps)==set(goals['best']),'goal rows')
    return dict(data=evidence,visited=len(source['seen']),quartets=goals['covered'],
        native=pack_bank(root,native,native,source['native'],False,old),goal=pack_bank(root,native,maps,goals['best'],True,old))
def legacy():
    setup()
    how=procedure();reg=paired_register(OLD,dict(protocol=how,condition='historic calibration only; not a new line'),PKG+[X/'resolved.json'])
    j=read(X/'resolved.json')['registrations']
    native=native_input(read(F/'family-frontier/train.json')['native'])
    def stream(title,n):
        c=j[title]
        with (F/'runs'/title/'groups.jsonl').open('rb') as f:raw=b''.join(itertools.islice(f,c['groups']))
        require(sha(raw)==c['prefix'],'old prefix')
        return [json.loads(line) for line in raw.splitlines()],sha(raw)
    source=assemble(native,how,stream)
    check=read(X/'checks/history.json')
    require(sha(pack(source['native']))==check['selected'] and sha(pack(source['goals']['best']))==check['labels'],'old selections')
    report=make(OLD,native,source,True);report.update(registration=reg)
    print('control',report,flush=True);save(OLD/'verified.json',report)
def origin(t):return HEAD if t in SPECIAL else FIRST
def register():
    setup()
    how=procedure()
    proof={a:read(origin(a)/'verified.json')['outputs'][a][-1] for a,n in how['order']}
    print('registration',paired_register(PACKED,dict(protocol=how,conditions=proof,layout=read(LAYOUT/'verified.json')['raw']),PKG+raw_inputs()))
def work(arm):
    setup();reg,spec=registered_spec(PACKED)
    files=[*raw_inputs(),*layout_files(arm),*peer_inputs(PACKED,['complete'])]
    for a,n in spec['protocol']['order']:files.extend(parent_files(origin(a),arm,tag(a,n)))
    opened=own_input(PACKED,arm,files)
    data,report=bundle(LAYOUT,arm)
    require(report['raw']==spec['layout'],'layout')
    native=native_input(data['family']['native'])
    def stream(a,n):
        m,st,tape,aux=verified_end(origin(a),arm,a,n)
        require(m['semantic']==spec['conditions'][a]['key'],'source')
        return [json.loads(row) for row in tape.splitlines()],m['semantic']
    source=assemble(native,spec['protocol'],stream)
    result=make(PACKED/arm,native,source)
    save(PACKED/arm/'read-set.json',sorted(opened))
    close(PACKED,arm,reg,result,result)
if __name__=='__main__':
    if sys.argv[1]=='control':legacy()
    elif sys.argv[1]=='run':
        register();run_pair(Path(__file__),PACKED,[])
    else:work(sys.argv[1])
