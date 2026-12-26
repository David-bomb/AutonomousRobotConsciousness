"""H-34/M-02. Independent physical replay of every service-bank command (zero, one and two edits)."""
from scope112 import *
import cutlist112,zlib
from collections import Counter,defaultdict
import servicerules112 as svc,walkproof112 as rules
HERE=Path(__file__);BASE=X/'checks/service-trips'/digest(HERE)[:10]
OLD=X/'checks/skill-groups'/digest(X/'servicebank112.py')[:10]
LIVE=X/'fresh-service'
def source(side):
    require(side in ('hist','live'),'side')
    root=OLD if side=='hist'else LIVE
    doc=read(root/'verified.json');require(doc['registration']==digest(root/'registration.json'),'registration')
    if side=='hist':
        arms=['hist'];require(digest(root/'data.z')==doc['data'],'historical')
        raw=(root/'data.z').read_bytes()
    else:
        arms=list('AB')
        for arm in arms:
            require(doc==read(root/arm/'done.json')==read(root/'sync'/arm/'complete.json') and
                doc['encoded']==digest(root/arm/'data.z'),'origin')
        raw=(root/'A/data.z').read_bytes()
        require(sha(zlib.decompress(raw))==doc['raw'],'decompressed')
    data=json.loads(zlib.decompress(raw))
    require(all(data['weights']==digest(root/a/'double.npz')for a in arms)and
        doc['detail']['selection']==sha(pack(data['selected']))and
        doc['detail']['blocks']==sha(pack(data['blocks'])) and len(data['blocks'])==50,'inputs')
    return root,doc,arms,data
def edits(ref,l,start):
    require(len(l)%7==0,'wrong alternatives')
    for offset in range(0,len(l),7):
        j=start+offset//7
        r=ref['commands'];require(j<len(r),'illegal branch')
        offered=[]
        for k,d,t in l[offset:offset+7]:
            require(k==j and t['commands'][:j]==r[:j]and int(t['commands'][j])==d,'bad prefix')
            offered.append(d)
        require(offered==[a for a in range(8)if a!=int(r[j])],'incomplete choices')
def assess(item,row,dist,choose):
    require(row['task_id']==item['task']and row['geometry']==dist['geometry']and
        row['required']==dist['required']and int(row['feasible_length'])==dist['minimum'],'training geometry')
    arena=rules.Arena(row);cost=(dist['shortest'],dist['minimum'])
    record=defaultdict(Counter)
    def walk(kind,r,start=0):
        v=rules.audit(arena,r,cost)
        record[kind].update(v);record[kind].update(continued=r['steps']-start)
    base=item['base'];walk('base',base)
    one=item['one'];edits(base,one,0)
    lookup={}
    for j,c,t in one:
        walk('one',t,j)
        lookup[j,c]=t
    single=item['single'];piv=sorted(set(map(tuple,item['pivots'].values())))
    require(piv==[(j,d)for j,d,_ in item['two']],'missing continuation')
    if single:
        steps=single['changes'];r=single['ride']
        require(len(steps)<=1 and r['success']and (r==base if not steps else r==lookup[steps[0],int(r['commands'][steps[0]])]),'first winner')
    ok=[]
    for j,c,trials in item['two']:
        ref=lookup[j,c];edits(ref,trials,j+1)
        for k,d,t in trials:
            walk('two',t,k)
            if t['success']:ok.append(([j,k],t))
    if choose:
        require(not single and (choose['changes'],choose['ride'])in ok and choose['task']==row['task_id'],'wrong teacher')
    return dict(name=row['name'],family=row['family'],task=row['task_id'],base=base['success'],status=base['status'],
       tape=sha(pack(base)),pivots=len(piv),single=int(bool(single and single['changes'])),eligible=int(bool(row['required']and not single)),
       rescued=int(bool(ok)),selected=int(bool(choose)),chosen=sha(pack(choose))if choose else None),record
def run(side):
    root,doc,arms,data=source(side);p=BASE/side
    control=read(svc.OUT/'verified.json')
    require(control['source'][name(svc.BANK)]==digest(svc.BANK)and control['records']==digest(svc.OUT/'maps.json'),'minimum')
    rows=[r for group in read(svc.BANK).values()for r in group];lengths=read(svc.OUT/'maps.json')
    selected={r['parent']:r for r in data['selected']}
    require(len(rows)==len(lengths)==1000 and len(selected)==len(data['selected']),'cardinalities')
    proof=[HERE,Path(cutlist112.__file__),Path(svc.__file__),Path(rules.__file__),X/'lengths112.py',svc.OUT/'verified.json',root/'verified.json']
    reg=save(p/'registration.json',dict(scope=side,files={name(f):digest(f)for f in proof},actor=doc['detail']['actor'],labels=data['policy']))
    by={};bands=defaultdict(Counter);totals=defaultdict(Counter)
    for i in range(0,1000,20):
        for arm in arms:
            f=root/arm/'groups'/str(i)
            pin=read(f.with_suffix('.json'))
            require(pin['policy']==data['policy'] and digest(f.with_suffix('.json'))==data['blocks'][str(i)]and
                pin['hash']==digest(f.with_suffix('.z')),'chunk')
        chunk=json.loads(zlib.decompress(f.with_suffix('.z').read_bytes()))
        require(len(chunk['maps'])==20,'size')
        for j,t in enumerate(chunk['maps'],i):
            row=rows[j];result,record=assess(t,row,lengths[row['task_id']],selected.get(j))
            counters={k:result[k]for k in ('base','pivots','single','eligible','rescued','selected')}
            bands[row['family']].update(counters)
            for k,v in record.items():totals[k].update(v)
            by[row['task_id']]=dict(result,physical=record)
        if i%200==0:print(side,i,totals['one']['rides'],totals['two']['rides'],flush=True)
    require(len(by)==1000,'maps')
    sums=Counter()
    for v in bands.values():sums.update(v)
    c=doc['detail']['counts']
    for k,j in [('base','native_wins'),('pivots','pivots'),('single','single'),('eligible','unsolved'),('rescued','solved')]:
        require(c[j]==sums[k],'count '+k)
    require(len(selected)==sums['selected']and c['native_steps']==totals['base']['steps'],'chosen')
    for k,n in [('one','single'),('two','double')]:
        for q,j in [('trials','rides'),('wins','success'),('steps','steps'),('new','continued')]:
            require(c[n+'_'+q]==totals[k][j],'physical '+k+q)
    h=save(p/'maps.json',by)
    print(name(p),save(p/'verified.json',dict(registration=reg,data=h,totals=totals,counts=sums,by_family=bands,
        signatures=arms,rides=sum(u['rides']for u in totals.values()),full=sum(u['steps']for u in totals.values()),
        executed=sum(u['continued']for u in totals.values()))),sums)
def compare():
    x,y=[BASE/k for k in ('hist','live')]
    for p in (x,y):require(read(p/'verified.json')['data']==digest(p/'maps.json'),'scope')
    a=read(x/'maps.json');b=read(y/'maps.json')
    require(a.keys()==b.keys(),'same maps')
    q={}
    for k in ('base','single','eligible','rescued','selected'):
        l={n for n in a if a[n][k]};r={n for n in b if b[n][k]}
        q[k]=dict(common=len(l&r),gained=sorted(r-l),lost=sorted(l-r))
    same=sum(a[n]['chosen']==b[n]['chosen']for n in a if a[n]['selected']and b[n]['selected'])
    z=dict(before=digest(x/'verified.json'),after=digest(y/'verified.json'),choices=q,same_selected=same,
           native_same=sum(a[n]['tape']==b[n]['tape']for n in a))
    print(name(BASE),save(BASE/'contrast.json',z),same,z['native_same'])
if __name__=='__main__':
    if sys.argv[1]=='compare':compare()
    else:run(sys.argv[1])
