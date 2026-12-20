"""T46. Two different producers: R44 full first-action counterfactuals, R45 features. H-16."""
from way112 import *
T_BANK=X/'new-start46'
S_FILES=WAYCODE+[Path(__file__),*[F/(k+'.py') for k in ('service_start44','service_turn_start_bank','rotation_probe','service_turn_start_train')]]
S_REF=F/'turn-start-bank'
C_REF=F/'start44'
def t_control():return X/'checks/turn-start'/digest(Path(__file__))[:10]
def start_api():
    c=vars(mx.margin_api())
    history112.extract(F/'service_start44.py',['collect'],c)
    return SimpleNamespace(**c)
def features(net,views):
    taken=[]
    h=net.head[0].register_forward_pre_hook(lambda module,x:taken.append(x[0].clone()))
    try:q=torch.cat([net(*batch(views[j:j+32],'cpu')) for j in range(0,len(views),32)])
    finally:h.remove()
    return torch.cat(taken),q
def read_probe(p,h):
    require(digest(p)==h,'probe hash')
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def transform(net,rows,record,env,maps):
    views=[];rewards=[];cmd=attempts=0
    for row in rows:
        rec=record[row['task_id']]
        for g in range(8):
            rot=env.transformed(row,g%4,g>=4)
            views.append(observation(course.CourseRide(rot).view()))
            r=np.zeros(8,np.float32)
            for a,t in enumerate(rec['rides']):
                if not t['success']:continue
                sim=course.CourseRide(rot)
                for j,c in enumerate(t['commands']):require(sim.step(int(maps[g,int(c)]))[1]==(j+1==t['steps']),'incorrect terminal')
                tr=sim.record()
                require(all(tr[u]==t[u] for u in ('success','status','steps','bumps','shortest','actual_return','refuels','repairs')),'turn physics')
                r[maps[g,a]]=tr['actual_return'];cmd+=tr['steps'];attempts+=1
            rewards.append(r)
    head,q=features(net,views)
    require(torch.all(head[:,623]==1).item(),'initial features')
    return dict(head=head.numpy(),q=q.numpy(),r=np.stack(rewards),cmd=np.asarray(cmd),attempts=np.asarray(attempts))
@torch.inference_mode()
def start_data(root,rows,margin,p44,p45,history=False):
    require(len(rows)==960 and all('train' in r['name'] for r in rows) and set(margin['trips'])==set(r['task_id'] for r in rows),'train')
    net=act.cpu_policy(p44);feat=act.cpu_policy(p45)
    tag=sha(pack(dict(actors=[net_digest(net),net_digest(feat)],rows=sha(pack(rows)),code=seal_code(S_FILES),baseline=sha(pack(margin['trips'])))))
    env=pair_env();ns=start_api()
    original={r['name']:margin['trips'][r['task_id']] for r in rows}
    require(len(original)==960,'duplicate label')
    overlaps={v['id']:v for v in margin['events'] if not v['step']}
    if history:
        trial=read(C_REF/'result.json');turn=read(S_REF/'result.json')
        require(digest(C_REF/'registration.json')==trial['registration'] and digest(S_REF/'registration.json')==turn['registration'],'integrity')
        require(read(S_REF/'registration.json')['baseline']==digest(C_REF/'result.json'),'parent')
    tapes={};sources={};counts=Counter()
    for i in range(0,960,16):
        g=rows[i:i+16]
        block,sources[str(i)]=mx.checkpoint_trace(root/'forks',str(i),lambda:ns.collect(net,g,original),tag)
        if history:
            f=C_REF/f'{i:04d}.json'
            require(digest(f)==trial['files'][f.name] and block==read(f),'R44 historical paths '+str(i))
        for row in g:
            t=row['task_id'];v=block[t];a=v['greedy'];u=original[row['name']]
            require(len(v['rides'])==8 and v['rides'][a]==u and int(u['commands'][0])==a,'R44 baseline')
            require(all(z['commands'][0]==str(j) and (.85<=z['actual_return']<=1. if z['success'] else not z['actual_return']) for j,z in enumerate(v['rides'])),'first command')
            if t in overlaps:
                require(overlaps[t]['values']==[x['actual_return'] for x in v['rides']] and overlaps[t]['action']==a,'W45 vs T46 common')
            tapes[t]=v
            wins=sum(r['success'] for r in v['rides'])
            counts.update(states=1,won=u['success'],any_win=bool(wins),savable=bool(wins) and not u['success'],wins=wins,
                    episodes=8,commands=sum(r['steps'] for r in v['rides']),shared=t in overlaps)
        if not i%160:print(utc(),root.name,'fork',i,dict(counts),flush=True)
    require(counts['shared']==len(overlaps),'missed overlaps')
    maps=np.array([env.action_map(g%4,g>=4) for g in range(8)])
    blocks={};checks=Counter();silent=torch.ones(feat.head[0].out_features,dtype=torch.bool)
    for i in range(0,960,20):
        f=root/'start'/f'{i:04d}.npz';p=f.with_suffix('.json')
        if not p.exists():
            h=save_np(f,transform(feat,rows[i:i+20],tapes,env,maps))
            save(p,dict(sha=h,policy=tag))
        spec=read(p);require(spec['policy']==tag,'turn source')
        z=read_probe(f,spec['sha'])
        blocks[f.name]=spec['sha']
        if history:
            y=read_probe(S_REF/f.name,turn['files'][f.name])
            require(sorted(y)==sorted(z),'fields')
            for k,v in y.items():
                require(v.dtype==z[k].dtype and np.array_equal(v,z[k]),'T46 '+k+' '+f.name)
        r=z['r'].reshape(20,8,8)
        require(all(np.array_equal(r[:,0],r[:,g,maps[g]]) for g in range(8)),'rotated rewards')
        checks.update(rows=len(z['q']),commands=int(z['cmd']),verified=int(z['attempts']),parents=len(r),positive=int((r[:,0].max(1)>0).sum()))
        silent&=~feat.head[:2](torch.from_numpy(z['head'])).ne(0).any(0)
        if not i%200:print(utc(),root.name,'turn',i,dict(checks),flush=True)
    require(checks['verified']==8*counts['wins'] and checks['positive']==counts['any_win'],'totals')
    if history:
        require(all(k=='shared' or trial['counts']['all'][k]==v for k,v in counts.items()) and checks==turn['counts'],'past counts')
        require(silent[read(F/'turn-start45/registration.json')['units']].all().item(),'old units')
    return dict(tapes=tapes,blocks=blocks,sources=sources,maps=maps.tolist()),dict(policy=tag,actors=[net_digest(net),net_digest(feat)],first=counts,turn=checks,
        silent=torch.where(silent)[0].tolist(),tapes=sha(pack(tapes)),blocks=sha(pack(blocks)))
def start_reference():
    cpu_only();root=t_control()
    spec=dict(scope='T46 first-action reconstruction only',actors={k:digest(checked_index()[k]) for k in ['R44','R45']},train=digest(CASES),archive=digest(A/'seal.json'))
    require(read(C_REF/'registration.json')['actor']==spec['actors']['R44'] and read(S_REF/'registration.json')['actor']==spec['actors']['R45'],'actors')
    reg=pin(root,spec,[*S_FILES,C_REF/'result.json',S_REF/'result.json',F/'turn-start45/registration.json'])
    material,detail=start_data(root,read(CASES)['native'],hist_margin()[0],archival('R44'),archival('R45'),True)
    h=save(root/'data.z',zlib.compress(encode_material(material),4))
    save(root/'verified.json',dict(registration=reg,data=h,detail=detail))
    print(name(root),detail,flush=True)
def register_t():
    spec=dict(actors={k:pair_input(pathspec(k)) for k in ('R44','R45')},data=read(FRESH_MARGIN/'verified.json')['raw'],
              maps=read(LAYOUT/'verified.json')['raw'],rule='same-arm only. R44 actions and continuations. R45 embeddings + logits. all eight orientations.')
    return paired_register(T_BANK,spec,S_FILES+raw_inputs())
def new_t(arm):
    setup();reg,spec=registered_spec(T_BANK)
    opened=own_input(T_BANK,arm,[*raw_inputs(),*layout_files(arm),*layout_files(arm,FRESH_MARGIN),*plan_input(),*peer_inputs(T_BANK,['complete']),
               *packed_parent(pathspec('R44'),arm),*packed_parent(pathspec('R45'),arm)])
    rows,layout=bundle(LAYOUT,arm);margin,seal=bundle(FRESH_MARGIN,arm)
    require(layout['raw']==spec['maps'] and spec['data']==seal['raw'],'source data')
    parents={k:source_receipt(pathspec(k),arm) for k in ('R44','R45')}
    require({k:receipt(v[0]) for k,v in parents.items()}==spec['actors'],'actors')
    payload,details=start_data(T_BANK/arm,rows['family']['native'],margin,*[parents[k][1]['net'] for k in ('R44','R45')])
    save(T_BANK/arm/'reads.json',sorted(opened));close(T_BANK,arm,reg,payload,details)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':start_reference()
    elif mode=='run':register_t();run_pair(Path(__file__),T_BANK,[])
    else:new_t(mode)
