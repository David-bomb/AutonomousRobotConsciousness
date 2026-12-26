"""Assemble the second stock on each arm. Additional control: quantify exactly which demonstrations change."""
from unseen112 import *
import prefixes112 as px
FINAL_CODE=AUGCODE+px.PCODE+[Path(__file__)]
BANKS=[LAYOUT,REFRESH,px.REV,px.PREFIXES,PANELS]
FINAL=[ADMIT,X/'unseen',X/'returning']
def files_panel(arm):
    info,meta=bundle(PANELS,arm)
    return [PANELS/arm/k for k in info['files']]
def proposals(arm):
    bankers=bundle(px.REV,arm)[0]['banks'];events=bundle(px.PREFIXES,arm)[0]
    bankers[AUXILIARY[2]]=events['best']
    for k in AUXILIARY:
        for t,v in bankers[k].items():yield t,None,v.get('record',v),k,t
    for t,d in sorted(events['release'].items()):
        for i,r in d['native_records'].items():yield t,None,r,'release',[t,i]
    panel=bundle(PANELS,arm)[0]
    for k in ['leader34','candidate1','candidate2','candidate3','mixture']:
        files=sorted(v for v in panel['files'] if v.startswith('service-source-transfer/' if k=='mixture' else 'service-specialists/'+k+'/train/'))
        require(len(files)==(36 if k=='mixture' else 48),'panels')
        for f in files:
            p=PANELS/arm/f;require(digest(p)==panel['files'][f],'panel')
            for r in read(p):yield None,r['name'],r,'mixture' if k=='mixture' else 'greedy-'+k,f
def final_reg(final):
    root,inputs=(INVENTORY,FINAL) if final else (ADMIT,BANKS)
    spec=dict(origins={name(x):read(x/'verified.json')['raw'] for x in inputs},
              plus={} if final else points(boundaries2(),False),historical=[703,771],
              rule='first take minimum (length, commands) in candidate order, then new 3x32, then S37 forward else inverse on unreached')
    paired_register(root,spec,[*FINAL_CODE,stock_proof(),X/'resolved.json'])
def fresh_collect(final,arm):
    setup();root,inputs=(INVENTORY,FINAL) if final else (ADMIT,BANKS)
    reg,spec=registered_spec(root)
    files=[] if final else materials(spec['plus'],arm)+files_panel(arm)
    opened=own_input(root,arm,[*files,*[p for r in inputs for p in layout_files(arm,r)],*peer_inputs(root,['complete'])])
    require(spec['origins']=={name(r):bundle(r,arm)[1]['raw'] for r in inputs},'all banks')
    if not final:
        env=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        old=bundle(REFRESH,arm)[0]
        payload,alt,stats=combine(spec['plus'],arm,env,old,proposals(arm),{})
        payload['missing']=sorted(env.keys()-payload['best'].keys())
        require(len(payload['best'])+len(payload['missing'])==960 and trace(alt)==trace(payload['best']),'all maps')
    else:
        payload=bundle(ADMIT,arm)[0];data=payload['best'];added=[]
        for r in FINAL[1:]:
            b=bundle(r,arm)[0]
            require(set(payload['missing'])==set(b['missing'])|set(b['best']) and set(b['best']).isdisjoint(b['missing']),'remaining')
            require(not (data.keys()&b['best'].keys()),'overlap')
            data.update(b['best']);payload['missing']=b['missing'];added.append(len(b['best']))
        stats=dict(selected=len(data),missing=len(payload['missing']),additions=added,source=Counter(z['source'] for z in data.values()))
        require(stats['selected']+stats['missing']==960,'partitions')
    save(root/arm/'read-set.json',sorted(opened))
    close(root,arm,reg,payload,stats)
def diagnostic():
    reference=read(stock_proof());control=read(side112.shelf()/'verified.json')
    root=X/'checks/stock-effect'/digest(Path(__file__))[:10]
    spec=dict(prior=digest(stock_proof()),teacher=control['result'],only='remove additional panels, 22 and 46, fixed teacher. No missing geometry admitted.')
    pin(root,spec,[*FINAL_CODE,stock_proof(),side112.shelf()/'verified.json'])
    prior=read(FIRST_STOCK)
    best={t:dict(record=v['record'],source='original680') for t,v in prior['best'].items()}
    reference_native=native_input(read(CASES)['native'])
    consume(points(boundaries2(),True),'hist',best,reference_native,defaultdict(Counter),used=prior['prefixes'])
    _,ref,_,_,ctx,_,_=side112.prepare_side('hist')
    diffs=compare_stock(trace(best),trace(ctx['pool']))
    require(diffs==reference['info']['delta'],'stock comparison')
    ctx.update(which='ablate',root=root,pool=best)
    labels=read(CONTROL/'second/hist/result.json')['files']
    def different_source(f,sha_):
        if f.parent.name=='tasks' and f.parent.parent.name=='ablate':f=CONTROL/'second/hist/tasks'/f.name
        require(sha_==digest(f),'certificate')
        return f
    ctx['filesame']=different_source
    parents=read(X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json'))['parents']
    results={};batches=Counter()
    for t in sorted(diffs['new']+diffs['changed']):
        old=read(ref/'tasks'/(t+'.json'))
        if t not in best:reason='missing' if t in parents else 'unselected-only'
        else:
            ctx['process'](t)
            alt=read(root/'tasks'/(t+'.json'))
            if alt.get('withheld'):reason='unknown-geometry'
            elif 'file' in old and 'file' in alt:reason='same-labels' if old['file']==alt['file'] else 'different-labels'
            elif 'file' in old:reason='excluded'
            elif 'file' in alt:reason='newly-admitted'
            else:reason='neither'
        result=dict(reason=reason,draws=parents.get(t,0),selected=t in parents)
        batches[reason]+=result['draws']
        results[t]=result
    require(sum(batches.values())==7973,'support')
    stats=Counter(r['reason'] for r in results.values())
    save(root/'result.json',dict(stats=stats,draws=batches,cases=results))
    print(name(root),stats,batches)
if __name__=='__main__':
    if sys.argv[1]=='control':diagnostic()
    else:
        final=sys.argv[1]=='finish'
        require(sys.argv[1] in ('build','finish'),'stage')
        if sys.argv[2]=='run':final_reg(final);run_pair(Path(__file__),INVENTORY if final else ADMIT,[sys.argv[1]])
        else:fresh_collect(final,sys.argv[2])
