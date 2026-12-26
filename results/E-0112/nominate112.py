"""H-25. Train-only complementarity test against all three candidate teachers.
Never open the mixed original selection summary. Never select by dev.
"""
from scope112 import *
import walkproof112 as motion
import ast,collections,zlib
HERE=Path(__file__);BASE=X/'checks/training-nomination'/digest(HERE)[:10]
CODE=F/'orientation37_sources.py'
ACTORS=('leader34','candidate1','candidate2')
def stage_gate():
    return X/'checks/teacher-gates'/digest(X/'gatepairs112.py')[:10]
def choice(stats):
    options=[(min(r['own'],r['other']),r['either'],k)for k,r in stats.items()
             if min(r['own'],r['other'])>=20 and min(r['own_families'],r['other_families'])>=4]
    return (max(options)[2] if options else None),sorted(options,reverse=True)
def controls():
    line,=[n for n in ast.parse(CODE.read_text('utf-8-sig')).body if isinstance(n,ast.Assign)and ast.unparse(n.targets[0])=='KEYS']
    require(ast.literal_eval(line.value)==ACTORS,'policy names')
    cfg=dict(own=20,other=20,either=60,own_families=4,other_families=4)
    bads={}
    for k in ('own','other','own_families','other_families'):
        bads[k]=choice({'candidate1':dict(cfg,**{k:cfg[k]-1})})[0]
    require(not any(bads.values()),'false eligibility')
    tie=choice({k:cfg for k in ACTORS})[0];require(tie=='leader34','last key is lexical')
    mix=choice({'candidate1':cfg,'candidate2':dict(cfg,either=61)})[0];require(mix=='candidate2','second key')
    other=choice({'candidate1':dict(cfg,either=55,own=21,other=21),'candidate2':cfg})[0];require(other=='candidate1','minimum')
    return dict(bound=cfg,refused=bads,tie=tie,coverage=mix,minimum=other)
def verify(folder):
    c=read(folder/'verified.json');require(c['registration']==digest(folder/'registration.json'),'pair')
    return c
def panel(root,mode):
    report=verify(root)
    if mode=='archive':
        require(digest(root/'result.json')==report['source'],'material')
        return read(root/'result.json')
    a,b=[(root/d/'data.z').read_bytes()for d in 'AB']
    require(a==b and sha(a)==report['encoded']and sha(zlib.decompress(a))==report['raw'],'panels')
    return json.loads(zlib.decompress(a))
def run(mode):
    test=controls();hist=mode=='archive';require(mode in ('archive','live'),'mode')
    root=(X/'checks/panels'/digest(X/'panels112.py')[:10]) if hist else X/'policies'
    second=X/('historic-teachers'if hist else'teachers')/'second'
    phases=['hist']if hist else['A','B']
    gate=stage_gate()/mode/'second/verified.json'
    require(read(gate)['teacher']==digest(second/'verified.json') and read(gate)['stage']=='second','second evidence')
    result=verify(second);tbl=panel(root,mode)
    for s in phases:require(digest(second/s/'result.json')==result['result'],'teacher result')
    data=read(second/phases[0]/'result.json');ids=data['order']
    rows={r['task_id']:r for r in motion.curriculum()['family']['native']};_,lengths=motion.materials()
    require(len(ids)==len(rows)==960 and list(rows)==ids,'layout')
    if not hist:
        p=read(root/'registration.json')['spec']['parents'];r=read(second/'registration.json')['spec']['parents']
        require(p['candidate1']==r['old'],'H33 weight or budget')
    sources={};totals={};witness={}
    for k in ACTORS:
        series=[];logs={}
        for i in range(0,len(ids),20):
            item='service-specialists/'+k+'/train/'+format(i,'04d')+'.json'
            paths=[root/s/item for s in phases]
            require(all(digest(p)==tbl['files'][item]for p in paths),'panel batch')
            logs[item]=tbl['files'][item];group=read(paths[0]);require(len(group)==20,'batch')
            series.extend(group)
        totals[k]=collections.Counter()
        for tid,rec in zip(ids,series,strict=True):
            totals[k].update(motion.audit(motion.Arena(rows[tid]),rec,lengths[tid]))
        sources[k]=series;witness[k]=sha(pack(logs))
    out={k:dict(own=[],other=[],both=[])for k in ACTORS}
    for i,tid in enumerate(ids):
        paths=[second/s/'tasks'/(tid+'.json')for s in phases]
        require(all(digest(p)==data['files'][tid]for p in paths),'case')
        case=read(paths[0])['base']
        require(case['old']['greedy']==sources['candidate1'][i],'H33 direction or policy drift')
        a=case['new']['greedy']['success']
        for k,r in sources.items():
            b=r[i]['success']
            if a or b:out[k]['both' if a and b else 'own'if a else'other'].append(tid)
    def families(ts):return len({rows[t]['family']for t in ts})
    stats={k:dict(own=len(v['own']),other=len(v['other']),both=len(v['both']),either=sum(map(len,v.values())),
                  own_families=families(v['own']),other_families=families(v['other'])) for k,v in out.items()}
    new,ranking=choice(stats)
    if hist:
        reference=F/'second-policy-decisions/data-registration.json'
        require(new==read(reference)['alternate']=='candidate1','historical transfer')
    else:
        reference=BASE/'archive/verified.json'
        require(read(reference)['selected']=='candidate1' and read(reference)['code']==digest(HERE),'historical proof')
    cert=dict(code=digest(HERE),historical=hist,upstream=digest(CODE),checks=test,panel=digest(root/'verified.json'),
              pair=digest(second/'verified.json'),base=digest(gate),reference=digest(reference),sources=witness,
              candidate_trajectories=totals,counts=stats,ranking=ranking,selected=new,as_registered=new=='candidate1',
              profiles=save(BASE/mode/'maps.json',out),
              limit='train only. The designated ancestor is H33 irrespective of ranking. This audit provides no selection by held scores.')
    save(BASE/mode/'verified.json',cert)
    print(name(BASE),mode,new,stats)
if __name__=='__main__':run(sys.argv[1])
