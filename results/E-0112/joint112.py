"""H-04. Joint counterfactual, separate from both independent lanes.
One fully verified current R39, same budgets. Hold nine historical supervisory sources fixed.
Re-encode the old public inputs with each new network. Select T46 units on its own R45.
Service examples and U46 are always collected on present R48, compression on its RN49.
"""
from sameparent112 import *
import sameparent112,reencode112,origin112,servicebank112
TRACE_DIR=X/'checks/joint-data'/digest(Path(__file__))[:10]
REPLACED=(*START,'T46',*POST)
EVIDENCE=[*CCODE,Path(__file__),Path(sameparent112.__file__),Path(origin112.__file__),
           Path(reencode112.__file__),Path(servicebank112.__file__),*plan_input(),*tail_inputs(),CASES,SKILL_MAPS,SKILL_RULE]
@torch.inference_mode()
def legacy_start(weights,rows,check=False):
    old,source=start_train('hist')
    h=act.cpu_policy(weights);env=pair_env()
    h0,q0=[],[]
    for i in range(0,len(rows),20):
        states=[observation(course.CourseRide(env.transformed(r,g%4,g>=4)).view()) for r in rows[i:i+20]for g in range(8)]
        x,q=features(h,states)
        h0.append(x);q0.append(q)
    z=dict(head=torch.cat(h0),q=torch.cat(q0),r=old['r'])
    require(torch.equal(z['head'][:,544:],old['head'][:,544:]),'unchanged local view')
    require(z['q'].shape==z['r'].shape==(7680,8),'size')
    if check:require(torch.equal(old['q'],z['q']) and torch.equal(old['head'],z['head']),'start anchor')
    pair=[source['actors'][0],initial_weights(weights)]
    data=dict(actors=pair,policy=sha(pack(dict(actors=pair,old=source['policy'],signals=act.summary_tensor(z)))))
    return z,data
def teacher(root,origin,reg,rows):
    w=origin[1]['net'];setup(95002)
    d=root/'r48-native'
    panel,stats=act.live_panel(w,rows,d);tr=read(d/'trips.json')
    with patch.object(reencode112,'material_root',lambda *_:d),patch.object(reencode112,'view_data',lambda *_:(panel,tr,stats)):
        book,facts=reencode112.prepare('W48','contrast',w,rows)
    require(book['canonical']==act.summary_tensor(panel),'R48 canonical scope')
    save(d/'geometry.json',dict(before=stats,canonical=book,replay=facts))
    bundle_,profile=service_build(root/'service',w)
    save(root/'service'/'material.json',dict(data=bundle_,profile=profile))
    values=read_probe(root/'service/double.npz',bundle_['weights'])
    x={k:torch.from_numpy(a)for k,a in values.items()}
    require(bundle_['signature']==act.summary_tensor(x) and profile['actor']==initial_weights(w),'new service')
    sample,m=compile_teacher(w,x,bundle_)
    with context_fit():
        return fit_teacher(root,'hist',reg,origin,teaching_settings(),schedule()['U46']['thresholds'],sample,m,panel,
                           dict(stats,canonical=book['canonical'],trained_on=profile),scope='joint fixed upstream only')
def start(anchor=False):
    cpu_only();rows=read(CASES)['native']
    if anchor:
        w=archival('R45');v,data=legacy_start(w,rows,True)
        proof=dict(actor=initial_weights(w),data=data,signal=act.summary_tensor(v),code=seal_code(EVIDENCE))
        save(TRACE_DIR/'fixture.json',proof)
        print(name(TRACE_DIR),'historical R45 exact',len(v['q']));return
    ready=read(TRACE_DIR/'fixture.json')
    require(ready['code']==seal_code(EVIDENCE),'evidence code')
    setup();layout,info=bundle(LAYOUT,'A')
    require(layout['family']['native']==rows,'different input release')
    root=TRACE_DIR/'joint'
    branch=pathspec('R39')
    donor=source_receipt(branch,'A')
    require(pair_input(branch)==receipt(donor[0]),'same R39')
    settings=schedule()
    reg=pin(root,dict(purpose='nine historical label sources held, no import of historical weights into fits',
        method='conditional on fresh R39; own R45, U46 and RN49 activation panels. Primary and contrast strictly separate.',
        late=settings,measure='frozen greedy E-0018 at every registered stage end, no selection',
        source={k:readout(k,None)for k in REPLACED},layout=info['raw'],r39=receipt(donor[0]),
        service=teaching_settings(),east=end_settings(),archive=digest(A/'seal.json'),device=profile(torch)),
        [*EVIDENCE,TRACE_DIR/'fixture.json',WAY/'R39/verified.json'])
    prior={'R39':donor};studied={};units=None
    for k in NET_ORDER[1:]:
        from_point=prior[PREV[k]]
        rule=settings[k];p=from_point[1]['net']
        setup(rule['seed'])
        folder=root/k
        if k in START:
            res,track=early_prep(folder,'hist',k,reg,from_point,source_old(k),rule,strict_parent=False)
        elif k=='T46':
            z,t=legacy_start(p,rows)
            panel,meta=act.live_panel(p,rows,folder/'r45-native')
            with patch.object(turns,'wait_peer',lambda *args:None):
                res,track=turns.fit_start(folder,'joint',reg,from_point,(z,t,panel['head'],meta),rule)
            units=read(folder/'joint/T46-inputs.json')['units']
            require(len(set(units))==16,'units')
        elif k in POST:
            mat,bias=old_panel(k,p)
            save(folder/'held.json',bias)
            with context_fit():
                res,track=shape112.carry_shape(folder,'hist',k,reg,from_point,mat,rule,units,side='fixed_labels',strict=False)
        elif k=='U46':
            res,track=teacher(folder,from_point,reg,rows)
        elif k=='E50':
            panel,meta=act.live_panel(p,rows,folder/'rn49-native')
            res,track=transition_east(folder,'hist',reg,from_point,prior['U46'],panel,meta,units,end_settings())
        else:
            require('settings'in rule,'unmapped '+k)
            res,track=prepared_online(folder,'hist',k,reg,from_point,layout,rule,units=units if k=='R46' else None)
        require(res[0]['identity']['budget']==rule['thresholds'][-1],'end budget')
        meta,trips=origin112.evaluate(root,k,res)
        studied[k]=dict(registration=reg,proof=meta,track=track,parent=from_point[0]['semantic'])
        prior[k]=res
        save(folder/'verified.json',studied[k])
        print(utc(),k,meta['dev']['wins'],meta['end'],flush=True)
    save(root/'verified.json',dict(registration=reg,stages=studied))
def compare():
    root=TRACE_DIR/'joint';entry=read(root/'verified.json')
    require(entry['registration']==digest(root/'registration.json'),'registration')
    report={}
    for k,m in entry['stages'].items():
        f=root/k/'dev.json'
        require(digest(f)==m['proof']['dev']['tape'] and m==read(root/k/'verified.json'),'proof')
        a=read(f);b=measured(WAY/k,'A')
        require(b==measured(WAY/k,'B'),'fresh')
        r=online112.compare(a,b)
        report[k]=dict(left=sum(v['success']for v in a),right=sum(v['success']for v in b),paired=save(root/k/'delta.json',r),
                       common=r['common'],lost=len(r['lost']),gained=len(r['gained']),identical=r['identical'],
                       held_end=m['proof']['end'],fresh_end=source_receipt(pathspec(k),'A')[0]['end'])
    save(root/'comparison.json',dict(stages=report,scope='held vs own',source=digest(root/'verified.json')))
    print(name(root),{k:(v['left'],v['right'])for k,v in report.items()})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':start(True)
    elif mode=='run':start()
    elif mode=='compare':compare()
    else:raise ValueError('mode')
