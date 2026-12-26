"""H-03, H-19, M-19. Cross the three observed route pools with the three target pools.
Regenerate the paired evidence from fixed dev trajectories. No selection, no training or inference.
"""
from scope112 import *
import devpairs112 as pair,itertools,collections
HERE=Path(__file__); OUT=X/'checks/dose'/digest(HERE)[:10]
DRAWS=X/'checks/draw-sequences'/digest(X/'drawproof112.py')[:10]
SOURCES='0P1'
def location(label,phase):
    if 'P'in label:return X/'nominal-effect'/phase/label
    return X/('cross' if phase=='offline' else phase)/label
def banks():
    def signed(folder):
        p=X/folder;r=read(p/'verified.json')
        require(digest(p/'registration.json')==r['registration'],folder)
        return r
    old=signed('historical-experience');new=signed('experience')['detail']
    a={'0':old['native'],'P':signed('native-cut')['detail']['before'],'1':new['native']}
    b={'0':old['goal'],'P':signed('nominal-goals')['detail']['before'],'1':new['goal']}
    require(len({v['file']for v in [*a.values(),*b.values()]})==6,'distinct treatments')
    return a,b
def verify_one(k,points,conditions):
    native,goal=banks();w=k[0]=='W';root=location(k,'offline');s=read(root/'registration.json')['spec']
    f=DRAWS/(k+'.json');z=read(f)
    require(z['check']==digest(X/'drawproof112.py') and z['registration']==digest(root/'registration.json'),'index proof')
    expected=[native[k[1]]['file'],None if w else goal[k[2]]['file']]
    require(z['inputs']==expected and s['batch']==96 and s['seed']==95002 and s['rate']==.0001 and s['T']==.25 and s['grad_clip']==1.,'protocol')
    require(z['state_origin']==(None if w else 'W'+k[1]),'origin')
    budgets=[128,512,2048,8192]if w else[12288,16384,24576]
    require(s['sites']==s['dev']==budgets and s['label']==k,'dev thresholds')
    end=k+'-'+str(budgets[-1])
    for n in budgets:
        key=k+'-'+str(n)
        points[key]=pair.point(conditions['panel'],root,key)
        require(points[key][0]['key']==z['batches'][key]['key'],'indices signed for different model')
    parent=points[k+'-'+str(budgets[0])][0]['parent']
    require(parent==s['parent'] and (w or parent==points['W'+k[1]+'-8192'][0]['key']),'W state')
    r=location(k,'online')
    report,tasks=pair.book(r,False,conditions['atlas'],conditions['lengths'])
    t=read(r/'registration.json')['spec']
    require(t['label']==k and t['ancestor']['key']==points[end][0]['key'] and
            t['ancestor']['weights']==points[end][0]['weights'],'wrong deployment')
    tag=t['name']+'-65536';points[k]=pair.point(conditions['panel'],r,tag)
    require(points[k][0]['key']==report['boundaries'][tag]['receipt'],'late boundary')
    return dict(begin=parent,fit_budgets=budgets,registered=z['registration'],inputs=expected,draws=digest(f),
        counts=z['sizes'],observed=report),tasks
def run(which):
    all_=which=='all'
    require(which in ('baseline','all'),'mode')
    p=pair.dev.panel();a,b=pair.dev.rules.materials();f=pair.compare_fn(p)
    settings=dict(panel=p,atlas=a,lengths=b)
    labels=['W'+i for i in SOURCES]+['A'+i+j for i in SOURCES for j in SOURCES] if all_ else ['W0','W1','A00','A01','A0P']
    home=OUT/which;points={};summaries={};receipts={};orders={};sources={}
    for k in labels:
        u,v=verify_one(k,points,settings);receipts[k]=u;orders[k]=v
        print(k,[sum(points[t][0]['scores'].values())for t in [*(k+'-'+str(i)for i in u['fit_budgets']),k]],flush=True)
    require(len({r['begin']for k,r in receipts.items()if k.startswith('W')})==1,'same D25')
    def edge(x,y):
        q=pair.pairing(p,points[x],points[y],f)
        dest=x+'--'+y
        rec=dict(digest=save(home/(dest+'.json'),q),common=q['common'],gained=len(q['gained']),lost=len(q['lost']),same=q['identical'])
        summaries[dest]=rec
    for x in labels:edge(x+'-'+str(receipts[x]['fit_budgets'][-1]),x)
    for x,y in itertools.combinations(labels,2):
        if x[0]!=y[0]:continue
        for n in receipts[x]['fit_budgets']:edge(x+'-'+str(n),y+'-'+str(n))
        edge(x,y);u,v=orders[x],orders[y];ds=[i for i,(l,r)in enumerate(zip(u,v),1)if l!=r]
        sources[x+'--'+y]=dict(prefix=min(len(u),len(v)),different=len(ds),first=ds[0] if ds else None)
    if all_:require(len(summaries)==171 and len(points)==51 and len(sources)==39,'matrix coverage')
    meta=dict(check=digest(HERE),dependencies={q:digest(X/(q+'112.py'))for q in ('devpairs','devproof','walkproof','drawproof')},
        treatments=banks(),labels=digest(pair.dev.OUT/'panel.json'),receipts=receipts,
        points={k:v[0]for k,v in points.items()},pairs=summaries,ordering=sources,
        scope='No inference. Complete comparisons at each threshold. 65536 denotes a crossing, not equal realized work.')
    save(home/'verified.json',meta)
    print(name(home),len(points),len(summaries),flush=True)
if __name__=='__main__':run(sys.argv[1])
