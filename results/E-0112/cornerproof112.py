"""Independently derive all observable geometry, memory, action, reward and leaf rows.
No imports of the training sampler, policy or simulator. Disallow carrying private levels.
"""
from scope112 import *
from collections import Counter,defaultdict,deque
import walkproof112 as physics
import numpy as np,zlib
HERE=Path(__file__);OUT=X/'checks/turn-features'/digest(HERE)[:10];BASE=X/'corners'
SYMBOLS='?#.ABFR'
def twin(root,file,expected=None):
    a=root/'A'/file;h=digest(a)
    require(h==digest(root/'B'/file) and(expected is None or h==expected),'unbound '+name(a))
    return a
def material(root):
    v=read(root/'verified.json');require(digest(root/'registration.json')==v['registration'],'registration')
    raw=zlib.decompress(twin(root,'data.z',v['encoded']).read_bytes());require(sha(raw)==v['raw'],'content')
    return json.loads(raw)
def wave(g,s):
    q=deque(i for i,k in enumerate(g.map) if k==s)
    d=dict.fromkeys(q,0)
    while q:
        i=q.popleft()
        for j in g.moves(i):
            if j not in d:q.append(j);d[j]=d[i]+1
    return d
def alternative(g,seq):
    p=g.a;route=[];i=0;sites=[]
    while i<len(seq):
        a=int(seq[i]);m=g.moves(p);u=m[a]
        if g.map[u]in '.A'and u!=p and a<4 and i+1<len(seq):
            b=int(seq[i+1])
            if b<4 and (b-a)%2==1 and m[b]!=p:
                j=g.moves(u)[b]
                if j!=u and j in m[4:]:
                    a=m.index(j);u=j;i+=1
        if u!=p and g.map[u]in 'FR':sites.append(u)
        p=u;route.append(str(a));i+=1
    require(p==g.b,'terminal')
    return ''.join(route),sites
def arrays(g,r,fields):
    commands=np.frombuffer(r['commands'].encode('ascii'),dtype='u1')-48
    steps=len(commands);pos=g.a;target=g.b
    mem=np.ones((g.h,g.w),dtype='u1')
    surface=np.asarray([SYMBOLS.index(x)+1 for x in g.map],dtype='u1').reshape(-1,g.p)
    # Level parses the start into a coordinate and leaves traversable floor in the grid.
    surface.flat[g.a]=SYMBOLS.index('.')+1
    block=surface[1:-1,1:-1];mem[block>=6]=block[block>=6]
    tiles=np.empty((steps,g.h,g.w),dtype='u1')
    posx=np.empty(steps,dtype='i2');posy=posx.copy()
    local=np.zeros((steps,83),dtype='f4');window=np.empty((steps,3,3),dtype='u1')
    last=8;moved=2;entered=[];seen=set();visible={}
    for i,a in enumerate(commands):
        y,x=divmod(pos,g.p);posx[i]=x-1;posy[i]=y-1
        w=surface[y-1:y+2,x-1:x+2];window[i]=w
        v=slice(max(0,y-2),min(y+1,g.h)),slice(max(0,x-2),min(x+1,g.w))
        mem[v]=block[v];tiles[i]=mem
        for m,dist in enumerate(fields):
            if pos in dist:local[i,4+2*m:6+2*m]=np.log1p(dist[pos])/np.log1p(g.n),1
        local[i,71+last]=1;local[i,80+moved]=1
        moves=g.moves(pos)
        if w.max()>=6:
            key=(pos,last,moved,mem.tobytes())
            if key not in seen:
                seen.add(key)
                allow={d for d,t in enumerate(moves)if t!=pos}
                offer={d for d in allow if g.map[moves[d]]in 'FR'}
                visible[str(i)]=dict(visible=True,center=g.map[pos]in 'FR',near=bool(offer),
                   choice=bool(offer and allow-offer),accept=int(a)in offer,hit=int(a)not in allow,before=not entered)
        nxt=moves[int(a)]
        if nxt!=pos and g.map[nxt]in 'FR':entered.append(nxt)
        last=int(a);moved=int(nxt!=pos);pos=nxt
    return (posx,posy,target%g.p-1,target//g.p-1,local,commands,tiles,window),visible,entered
def moved(a,turn,mirror):
    return np.rot90(a[:,:,::-1] if mirror else a,k=-turn,axes=(1,2))
def oriented(block,data,off,r,glob,role,leaves,directions):
    posx,posy,bx,by,local,seq,tiles,window=data;n=len(seq);h,w=tiles.shape[1:]
    for k in range(8):
        flip,turn=divmod(k,4);p,q,u,v,x,y=w,h,bx,by,posx,posy
        if flip:u,x=p-1-u,p-1-x
        for _ in range(turn):u,v,x,y,p,q=q-1-v,u,q-1-y,x,q,p
        geometry=np.stack([x,y,np.full(n,u),np.full(n,v),np.full(n,p),np.full(n,q)],axis=1)
        table=np.asarray([4*(a//4)+(turn+((3 if a>=4 else 0)-a if flip else a))%4 for a in range(8)])
        target=table[seq]
        copy=local.copy()
        copy[:,0]=x.astype('f8')/max(1,p-1);copy[:,1]=y.astype('f8')/max(1,q-1)
        copy[:,2]=(u-x).astype('f8')/max(1,p-1);copy[:,3]=(v-y).astype('f8')/max(1,q-1)
        view=moved(window,turn,flip).reshape(n,9)
        copy[:,8:71]=np.eye(7,dtype='f4')[view-1].reshape(n,63)
        copy[:,71+table]=local[:,71:79]
        mem=np.zeros((n,64,64),dtype='u1')
        mem[:,:q,:p]=moved(tiles,turn,flip)
        stored=mem[:,:,::2]+16*mem[:,:,1::2]
        ix=slice(off,off+n)
        for field,arr in [('geometry',geometry),('packed_grid',stored),('local',copy),('action',target),('reward',np.full(n,r['actual_return'],dtype='f4'))]:
            val=block[field][ix]
            if not np.array_equal(arr,val):
                point=tuple(np.argwhere(arr!=val)[0])
                raise ValueError(('encoded mismatch',field,r['name'],k,point,val[point],arr[point]))
        if role=='raw':
            cardinal=(view[:,[1,5,7,3]]>2)
            sel=(cardinal.sum(axis=1)==1)&(target==cardinal.argmax(axis=1))
            sel[0]=False;which=np.flatnonzero(sel)
            leaves.extend((off+which).tolist());directions.extend(target[which].tolist())
        off+=n
    return off
def check():
    signed=read(BASE/'verified.json');spec=read(BASE/'registration.json')['spec'];detail=signed['detail'];data=material(BASE)
    for folder,h in spec['inputs'].items():
        other=read(X/folder/'verified.json');require(other['raw']==h and other['registration']==digest(X/folder/'registration.json'),'parent '+folder)
    original=json.loads(zlib.decompress(twin(BASE,'trips.z').read_bytes()))
    require(all(v==data[k]for k,v in original.items()),'source record')
    # Source digests were calculated before JSON converted integer timestamps to string keys.
    visible={t:{int(j):e for j,e in choices.items()}for t,choices in original['visible'].items()}
    require(sha(pack(visible))==detail['visible']and sha(pack(dict(original,visible=visible)))==detail['sources'],'source order')
    init=json.loads(zlib.decompress(twin(X/'experience','selected.z',read(X/'experience/verified.json')['detail']['data']).read_bytes()))['native']
    expected={k:{f:x for f,x in r.items()if not f.startswith('source_')}for k,r in init.items()}
    order=sorted(expected)
    for source in ['expansion','reexplore']:
        a=material(X/source);order+=a['order']
        require(set(a['order'])==set(a['wins']) and not set(a['order'])&expected.keys(),'overlap')
        expected.update({t:r['native']for t,r in a['wins'].items()})
    require(data['ids']==order and len(set(order))==len(order) and expected==data['raw'],'selection')
    rows={r['task_id']:r for r in physics.curriculum()['family']['native']}
    skills=defaultdict(Counter);totals=defaultdict(Counter);changed=[];allleaves=[];checks=Counter();fate=Counter()
    for role in ('raw','diagonal'):
        pos=0;ptr=0
        for rec in data['blocks'][role]:
            p=twin(BASE,role+'/'+rec['file'],rec['sha'])
            require(read(p.with_suffix('.json'))==rec and
                digest(p.with_suffix('.json'))==digest(BASE/'B'/role/p.with_suffix('.json').name),'paired shard manifest')
            require(pos==rec['offset']and rec['ids']==order[ptr:ptr+len(rec['ids'])],'shard order')
            ptr+=len(rec['ids'])
            with np.load(p,allow_pickle=False)as z:block={n:z[n]for n in z.files}
            require(set(block)=={'geometry','local','action','reward','packed_grid'}and all(len(a)==rec['n']for a in block.values()),'model interface')
            off=0;leaves=[];directions=[]
            for tid in rec['ids']:
                env=physics.Arena(rows[tid]);d=env.distance();h=env.least(d)
                skill='optional'if d<=min(env.fuel,env.health*2)else'on_path'if d==h else'detour'
                r=data[role][tid];tape=r['commands']
                totals[role].update(physics.audit(env,r,(d,h)))
                vals,found,visits=arrays(env,r,[wave(env,c)for c in 'FR'])
                alt,stops=alternative(env,expected[tid]['commands'])
                require(alt==data['diagonal'][tid]['commands'] and stops==visits,'service sequence or transform changed')
                if role=='diagonal':
                    before=expected[tid];n=before['steps']-r['steps'];choice=any(x['choice'] and not x['center']for x in found.values())
                    require(n>=0 and r['actual_return']+1e-10>=before['actual_return']and found==data['visible'][tid],'window')
                    if n:changed.append(tid)
                    skills[skill].update(maps=1,changes=n,shorter=n>0,choice=choice,gain=r['actual_return']>before['actual_return'])
                    checks.update(raw=before['steps'],new=r['steps'],switches=n,choice=choice)
                off=oriented(block,vals,off,r,pos,role,leaves,directions)
            require(off==rec['n'] and leaves==rec['leaves']and directions==rec['departures'],'leaf class')
            allleaves.extend(pos+i for i in leaves);fate.update(directions);pos+=off
            if ptr%80==0:print(role,ptr,pos,flush=True)
        require(ptr==len(order)and pos==8*totals[role]['steps'],'total')
    require(detail['stats']==checks and data['changed']==changed and len(changed)>=100,'gate')
    require(allleaves==data['leaf'] and sha(pack(allleaves))==detail['leaf'] and set(fate)==set(range(4))and len(set(fate.values()))==1,'departures')
    report=dict(tool=digest(HERE),sources=[digest(Path(physics.__file__)),digest(X/'lengths112.py'),digest(D/'maze/levels.py')],parent=digest(BASE/'verified.json'),rows=8*(checks['new']+checks['raw']),
        measured=totals,classes=skills,exits=fate,summary=checks,rule='Independent visible input and targets for every stored pre-action state. No policy fitting.')
    save(OUT/'verified.json',report);print(name(OUT),report['rows'],dict(skills))
if __name__=='__main__':check()
