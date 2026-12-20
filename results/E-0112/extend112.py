"""Step-specific enrollment and matched action streams for the size and sibling-goal controls."""
from discover112 import *
import roads112
OUTCOME=X/'extensions'
XDATA=F/'achieved-goal-diversity'
XDAT=F/'expanded-elite'
XCODE=ACQ_CODE+[Path(__file__),X/'roads112.py',*[F/(k+'.py') for k in ('achieved_goal_diversity','achieved_diversity_pack','achieved_diversity_training','expanded_elite','expanded_elite_data')]]
XS=('one-extra','all-extra')
ADDED=('elite-size-500','elite-size-573')
def extra_rows(native,goals,folder):
    ns=roads112.template()
    history112.extract(F/'achieved_goal_diversity.py',['first_move','match'],ns)
    by=defaultdict(list)
    for value in goals['bank'].values():
        for r in value:by[goals['sources'][r['task_id']]['task']].append(r)
    counts=Counter();families=Counter();all_matches={};extras={};answers={};options={}
    proof=read(folder/'result.json')['files']
    for n,(tid,old) in enumerate(sorted(by.items()),1):
        p=folder/'tasks'/(tid+'.json')
        require(digest(p)==proof[tid],'frozen teacher')
        src=read(p)['base']['new']
        pairs=ns['match'](native[tid],old,goals['sources'],[src['greedy'],*src['sampled']])
        all_matches[tid]=pairs
        if any(m['extra'] for m in pairs.values()):families[native[tid]['family']]+=1
        for key,m in pairs.items():
            items=m['extra']
            options[key]=[]
            counts.update(strata=1,matched=bool(items),extras=len(items),new_heading=any(e['first']!=m['original_heading'] for e in items),
                     three=len(items)==3,commands=sum(e['record']['steps'] for e in items))
            for z in items:
                task=z['task'];aid=task['task_id']
                require(aid not in extras and task['feasible_length']==z['record']['shortest']==m['length'],'extra target')
                options[key].append(aid);extras[aid]=task
                answers[aid]=dict(parent=tid,**z['record'])
        if n%120==0:print(utc(),folder.name,n,counts['extras'],flush=True)
    require(set(options)==set(goals['best']),'all original keys')
    gate=counts['matched']>=150 and sum(families.values())>=100 and len(families)>=6 and counts['new_heading']>=50
    return dict(counts=counts,matched_parents=sum(families.values()),families=families,gate=gate),options,extras,answers,all_matches
def stage_location(kind,hist):
    require(kind in ('size','goals'),'task family')
    return X/'checks/extra'/kind/digest(Path(__file__))[:10] if hist else OUTCOME/kind
def xmaterial(kind,root,native,prior,extra,hist):
    isgoal=kind=='goals'
    if isgoal:
        stats,options,tasks,records,details=extra_rows(native,prior['goals'],extra)
        ids=sorted(tasks)
        if hist:
            meta=read(XDATA/'data.json')
            require(meta['options']==options and meta['ids']==ids and stats['counts']==read(XDATA/'inventory.json')['counts'],'alternative ids')
    else:
        stats=dict(counts=dict(earlier=len(prior['native']),added=len(extra['wins'])),families=Counter(v['family'] for v in extra['wins'].values()))
        ids=extra['order']
        stats['gate']=len(ids)>=50 and len(stats['families'])>=4
        stats['sizes']=[len(prior['native'])+72,len(prior['native'])+len(ids)]
        options={};tasks=native;details=extra['wins'];records={t:v['native'] for t,v in details.items()}
        if hist:
            meta=read(XDAT/'data.json')
            require(ids==read(XDAT/'banks.json')['added'],'order')
    h=save(root/'sources.z',zlib.compress(encode_material(details),3))
    chunks=[];start=0;size=8 if isgoal else 16
    for j in range(0,len(ids),size):
        group=ids[j:j+size];i=j//size
        offset=0 if isgoal else len(prior['native'])+j
        block=arrays(tasks,records,native,group,offset,isgoal)
        if isgoal:
            block.pop('task');block.pop('orientation')
        n=len(block['action'])
        if hist:
            path=(XDATA/'shards'/f'{i:03}.npz') if isgoal else (XDAT/'data'/f'{i:02}.npz')
            ref=meta['shards' if isgoal else 'new_shards'][i]
            require(ref['ids']==group and digest(path)==ref['sha'],'historical receipt')
            compare_arrays(path,block)
        if not isgoal:
            block.pop('parent');block.pop('orientation')
            block['packed_grid']=compact(block.pop('grids'))
        h2=save_np(root/'part'/f'{i:04}.npz',block)
        chunks.append(dict(file=h2,offset=start,n=n,keys=group))
        start+=n
        if i%32==0:print(utc(),kind,i,start,flush=True)
    lengths=[len(records[t]['commands']) for t in ids]
    require(sum(lengths)*8==start,'states')
    if hist:require(meta['states' if isgoal else 'added_states']==start,'total')
    result=dict(ids=ids,options=options,families=[tasks[t]['family'] for t in ids],lengths=lengths,shards=chunks,
                n=start,inputs=h,report=stats)
    return result,dict(gate=stats['gate'],states=start,details=stats['counts'],inputs=h,shards=len(chunks))
def xcontrol(kind):
    cpu_only();root=stage_location(kind,True)
    prior=unpack_controls(OLD)
    if kind=='goals':
        require(read(CONTROL/'first/verified.json')['result']==digest(CONTROL/'first/hist/result.json'),'teacher proof')
        extra=CONTROL/'first/hist'
    else:
        wins=read(OREF/'expansion-result.json')['new_native_wins']
        extra=dict(order=order_sources(wins),wins=wins)
    pin(root,dict(kind=kind,orchard=digest(OLD/'selected.z'),reference='per-array equality',
                  contribution=digest(extra/'result.json') if kind=='goals' else sha(pack(extra))),XCODE+[CASES])
    info,detail=xmaterial(kind,root,native_input(read(CASES)['native']),prior,extra,True)
    require(detail['gate'],'unmet old criterion')
    save(root/'verified.json',dict(file=save(root/'bank.json',info),detail=detail))
    print(name(root),detail,flush=True)
def register_extra(kind):
    root=stage_location(kind,False)
    proof=stage_location(kind,True)/'verified.json'
    up=(read(PAIRS/'first/verified.json')['result'] if kind=='goals' else read(EXPAND/'verified.json')['raw'])
    plan=dict(kind=kind,origin=up,layout=read(LAYOUT/'verified.json')['raw'],source=read(PACKED/'verified.json')['detail']['data'],
              pilot='retain all dimensions and original gates',controls=read(proof))
    paired_register(root,plan,XCODE+[proof])
def own_extra(kind,arm):
    setup();root=stage_location(kind,False)
    reg,spec=registered_spec(root)
    files=layout_files(arm)+decision_files(arm)+(teacher_files(PAIRS/'first',arm) if kind=='goals' else layout_files(arm,EXPAND))
    opened=own_input(root,arm,[*files,*peer_inputs(root,['complete'])])
    maps,v=bundle(LAYOUT,arm)
    require(spec['layout']==v['raw'] and spec['source']==digest(PACKED/arm/'selected.z'),'layout')
    if kind=='goals':
        extra,b=own_teacher('first',arm);require(spec['origin']==b['result'],'R34')
    else:extra,b=bundle(EXPAND,arm);require(b['raw']==spec['origin'],'orientation')
    info,detail=xmaterial(kind,root/arm,native_input(maps['family']['native']),small_bank(arm),extra,False)
    save(root/arm/'read-set.json',sorted(opened));close(root,arm,reg,info,detail)
    require(detail['gate'],'sample gate')
def extra_files(kind,arm):
    root=stage_location(kind,False)
    return [*layout_files(arm,root),*list((root/arm/'part').glob('*.npz'))]
class IndexBank:
    """Replace repeated 32-byte rows by integer references without moving sample boundaries."""
    def __init__(self,home,info):
        self.n=info['n'];self.id=sha(pack(info));self.info=info
        self.edge=np.r_[0,np.cumsum(np.repeat(info['lengths'],8))]
        self.v={};flat=np.empty((self.n,64),np.int32)
        atlas=[];k=0
        for i,s in enumerate(info['shards']):
            p=home/'part'/f'{i:04}.npz'
            require(digest(p)==s['file'],'chunk hash')
            sl=slice(s['offset'],s['offset']+s['n'])
            with np.load(p,allow_pickle=False) as z:
                for key in z.files:
                    val=z[key]
                    if key=='packed_grid':
                        code,ix=np.unique(np.ascontiguousarray(val).view('V32').ravel(),return_inverse=True)
                        table=code.view(np.uint8).reshape(-1,32)
                        require(np.array_equal(val,table[ix.reshape(-1,64)]),'lossless')
                        flat[sl]=ix.reshape(-1,64)+k
                        atlas.append(table);k+=len(code)
                    else:
                        if key not in self.v:self.v[key]=np.empty((self.n,*val.shape[1:]),val.dtype)
                        self.v[key][sl]=val
        require(self.edge[-1]==self.n,'bounds')
        self.rows=flat;self.atlas=np.concatenate(atlas)
    def extract(self,idx):
        return dict(grids=unpack_grid(self.atlas[self.rows[idx]]),**{k:v[idx] for k,v in self.v.items()})
def index_source(kind,arm):
    if arm=='hist':
        h=stage_location(kind,True)
        require(digest(h/'bank.json')==read(h/'verified.json')['file'],'bank')
        return IndexBank(h,read(h/'bank.json'))
    h=stage_location(kind,False)
    info,r=bundle(h,arm)
    require(r['detail']['gate'],'support')
    return IndexBank(h/arm,info)
class MoreData:
    def __init__(self,key,native,plus,goal=None):
        self.key=key;self.native=native
        self.items=[native.id,plus.id,key]
        self.extra=plus
        self.shift=native.n
        if key in ADDED:
            n=len(native.names)
            limit=72 if key==ADDED[0] else len(plus.info['ids'])
            require(limit<=len(plus.info['ids']),'extension width')
            require(set(plus.info['ids']).isdisjoint(x[0] for x in native.names),'new maps')
            families=defaultdict(list)
            for i,f in enumerate([z[2] for z in native.names]+plus.info['families'][:limit]):families[f].append(i)
            self.opts=([v for _,v in sorted(families.items())],np.r_[native.edge,native.n+plus.edge[1:8*limit+1]])
            self.banks=[native,plus]
        else:
            require(key in XS,'treatment')
            self.items.append(goal.id)
            ref={t:i for i,t in enumerate(plus.info['ids'])}
            options=[[ref[k] for k in plus.info['options'][x[0]]] for x in goal.names]
            self.opts=(native.options,native.edge,native.n,goal.options,goal.edge,options,plus.edge)
            ns=dict(ARMS=XS,np=np,blake2b=hashlib.blake2b,earlier=SimpleNamespace(draw_mixed=OFF['draw_mixed']))
            history112.extract(F/'achieved_diversity_training.py',['replace_indices','draw'],ns)
            self.draw=ns['draw'];self.banks=[native,goal,plus]
        self.limits=np.r_[0,np.cumsum([b.n for b in self.banks])]
    def pick(self,rng):
        if self.key in ADDED:return OFF['draw'](rng,*self.opts)
        return self.draw(rng,self.opts,self.key)
    def loss(self,net,idx):
        require(idx.min()>=0 and idx.max()<self.limits[-1],'data index')
        data={}
        for i,bank in enumerate(self.banks):
            use=(idx>=self.limits[i])&(idx<self.limits[i+1])
            if not np.any(use):continue
            for k,v in bank.extract(idx[use]-self.limits[i]).items():
                if k not in data:data[k]=np.empty((len(idx),*v.shape[1:]),v.dtype)
                data[k][use]=v
        t=lambda k,d:torch.as_tensor(data[k],dtype=d,device='cuda')
        scores=net(t('grids',torch.uint8),t('geometry',torch.long),t('local',torch.float32))
        return OFF['objective'](scores,t('action',torch.long),t('reward',torch.float32))
if __name__=='__main__':
    k,mode=sys.argv[1:3]
    if mode=='control':xcontrol(k)
    elif mode=='run':register_extra(k);run_pair(Path(__file__),stage_location(k,False),[k])
    else:own_extra(k,mode)
