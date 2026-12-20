"""H-21. Keep the optional intermediate cohort only when strictly smaller than the full expansion."""
import extend112 as ex
from extend112 import *
import ast
HERE_FILE=Path(__file__)
WHERE=X/'checks/size-contract'/digest(HERE_FILE)[:10]
def legal(n,m,f):
    require(n>0 and 0<=f<=m,'counts')
    ok=m>=50 and f>=4
    widths=([72]if m>72 else [])+[m] if ok else []
    groups={ADDED[1]:m}if ok else {}
    if ok and m>72:groups={ADDED[0]:72,**groups}
    require(list(groups.values())==widths and len(widths)==len(set(widths)),'intermediate order')
    return dict(training_gate=ok,base=n,added=m,families=f,authorized=groups,sizes=[n+i for i in widths],
        optional_present=ADDED[0]in groups,historical_external_gate='unknown, no external qualification replayed')
def demo(n,m,f):
    base=SimpleNamespace(names=[('base-'+str(i),8,'f'+str(i%f))for i in range(n)],edge=np.arange(8*n+1),n=n*8,id='old')
    delta=SimpleNamespace(info=dict(ids=list(range(m)),families=['f'+str(i%f) for i in range(m)]),edge=np.arange(8*m+1),n=m*8,id='new')
    attempted={};sig={}
    for k in ADDED:
        try:
            ds=MoreData(k,base,delta)
            ids,numbers=ds.opts
            require(sorted(i for row in ids for i in row)==list(range((len(numbers)-1)//8)),'cohort')
            attempted[k]=int(numbers[-1])//8
            sig[k]=sha(pack([ids,numbers.tolist()]))
        except ValueError as err:
            require(str(err)=='extension width' and m<72 and k==ADDED[0],'unexpected refusal')
            attempted[k]='width refused'
    return dict(attempted=attempted,same=len(sig)==2 and len(set(sig.values()))==1)
def control():
    file=F/'expanded_elite_data.py'
    reg=pin(WHERE,dict(reference='Use the archived size expression in isolation; synthetic counts only. No external panel.',
                 sizes=[49,50,71,72,73,145],families=[3,4],initial=[428,389]),
          [HERE_FILE,Path(ex.__file__),file,XDAT/'banks.json'])
    raw=ast.parse(file.read_text('utf-8-sig'))
    code=[x.value for x in ast.walk(raw)if isinstance(x,ast.Assign)and any(isinstance(v,ast.Name)and v.id=='sizes'for v in x.targets)]
    require(len(code)==1 and {t.id for t in ast.walk(code[0])if isinstance(t,ast.Name)}=={'old','len','order'},'historical arithmetic')
    shape=compile(ast.Expression(code[0]),str(file),'eval')
    out=[]
    for n in (428,389):
        for m in (49,50,71,72,73,145):
            for f in (3,4):
                obs=demo(n,m,f);act=legal(n,m,f)
                old=eval(shape,{'__builtins__':{'len':len}},dict(old=range(n),order=range(m)))if m>=50 and f>=4 else []
                require(len(old)==len(act['sizes'])and (n!=428 or old==act['sizes']),'historical widths')
                require(all(obs['attempted'][k]==n+v for k,v in act['authorized'].items()),'enrollment')
                require(obs['same']==(m==72),'duplicate boundary')
                out.append(dict(prior=obs,formula_428=old,current=act))
    old=read(XDAT/'banks.json')
    require(len(old['old'])==428 and len(old['added'])==145 and legal(428,145,len(old['families']))['sizes']==old['sizes']==[500,573],'archived cohort')
    result=dict(registration=reg,cases=out,reference=old['sizes'],scoped='No historical error implied. The literal 500 is defined on a 428 base. Preserve the fixed +72 contrast on changed base.')
    save(WHERE/'verified.json',result)
    print(name(WHERE),len(out),old['sizes'],[x['current']['sizes']for x in out[:12]if x['current']['families']==4])
def enrollment(prior,data):
    tids=data['order'];wins=data['wins']
    require(tids==order_sources(wins)and len(set(tids))==len(tids)==len(wins)and not set(prior['native']).intersection(tids),'admission')
    require(len(prior['native'])==data['initial'],'start')
    for key in tids:
        rec=wins[key]['native']
        require(rec['success']and rec['steps']==len(rec['commands']),'candidate')
    x=legal(len(prior['native']),len(wins),len({v['family']for v in wins.values()}))
    x['order']=sha(pack(tids));x['prefixes']={k:sha(pack(tids[:n]))for k,n in x['authorized'].items()}
    return x
def register():
    root=stage_location('size',False)
    proof=stage_location('size',True)/'verified.json'
    require(read(WHERE/'verified.json')['registration']==digest(WHERE/'registration.json'),'edge controls')
    a,b=[enrollment(small_bank(s),bundle(EXPAND,s)[0])for s in 'AB']
    require(a==b,'eligibility differs')
    spec=dict(kind='size',origin=read(EXPAND/'verified.json')['raw'],layout=read(LAYOUT/'verified.json')['raw'],
        source=read(PACKED/'verified.json')['detail']['data'],controls=read(proof),cohorts=a,
        pilot='Training data and frozen historical settings only. Separate two-arm gate, closed prior grade not rechecked.')
    paired_register(root,spec,ex.XCODE+[proof,HERE_FILE,WHERE/'verified.json'])
    print(a,flush=True)
    require(a['training_gate']and a['optional_present'],'no two distinct arms. Record missing dependency before any transfer')
def live(kind,root,native,prior,extra,hist):
    require(kind=='size'and not hist,'only expanded training')
    x=enrollment(prior,extra)
    require(read(root.parent/'registration.json')['spec']['cohorts']==x and x['optional_present'],'eligibility')
    result,detail=original(kind,root,native,prior,extra,hist)
    require(detail['gate']==x['training_gate']and result['report']['sizes']==x['sizes'],'sizes')
    require(result['ids']==extra['order']and result['n']==8*sum(result['lengths']),'ordered records')
    require(all(v==len(extra['wins'][t]['native']['commands'])for t,v in zip(result['ids'],result['lengths'],strict=True)),'paths')
    detail['cohorts']=x
    return result,detail
original=ex.xmaterial
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':control()
    elif mode=='run':register();run_pair(HERE_FILE,stage_location('size',False),[])
    else:
        require(mode in ('A','B'),'arm')
        with patch.object(ex,'xmaterial',live):own_extra('size',mode)
