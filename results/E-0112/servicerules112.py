"""M-30. Validate the only additional raw training file for late stages and three metadata files."""
from scope112 import *
from lengths112 import Arena
import collections
HERE=Path(__file__);OUT=X/'checks/service-boundaries'/digest(HERE)[:10]
SIDE=X/'checks/side/9f7d572cdc';TAIL=X/'late-plan/tail';BANK=F/'service-skills-v1/train.json'
REG={SIDE/'eligibility.json':'99bdada6828f6195b522b65da173adbce8056dde0123dc5b9f7cd118724ba6b6',
     TAIL/'settings.json':'ea96b22ad892f71f71d676e1ce223eef8046ca8c09b7173b473ab4494710714c',
     TAIL/'verified.json':'89535dbc2066465fbdc82b72cf9d13436741eaeb84a246270dd0be4457bf7dc0',
     BANK:'114b397a543836d8e4a28feb3b1d322ae958e8cd113314ded6944f95d1744a92'}
PIN={X/'servicebank112.py':'b2e8ba1f289555498a401e7ee3f0e7943851bffa8250cb82a76739493944b2da',
     X/'lengths112.py':'dd5151cb34d1867443ad845ee9025d3f5beb039838936662d3e5614d84ded233',
     X/'side112.py':'9f7d572cdc1523a49e3b48ceadf832a8df35fee66b2f09449463e0fc9064a4f3',
     X/'tailplan112.py':'368ff5778c952db475bf22260efea14a82d8d787ce3349ac9c1fa952eb4f1193',
     SIDE/'verified.json':'3753ac2a79cfa39a48b2352e942dfc4918e0e8f9bbd9eb29234d08f045ec19b9',
     SIDE/'registration.json':'684ea308e28fb2571fe1d6b3cc57d3f31a6e0c4b0ddd236fbf9f1624ea0ba9db',
     TAIL/'registration.json':'4a5a56c98e3ebbfa6d60adb669bcbc304542c95dd36482191da7b877035e0249',
     X/'checks/training-ids.json':'789cb11eac67f4ef02fb69d11cd3128fceb63bf20914ce879750ca7ded4477dd',
     e(18)/'data/dev.jsonl':'c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537'}
def shape(grid):
    cells={(i,j) for i,row in enumerate(grid)for j,c in enumerate(row) if c!='#'}
    variants=[]
    for _ in range(4):
        y,x=zip(*cells)
        s=[''.join('.' if (i,j)in cells else '#' for j in range(min(x)-1,max(x)+2))for i in range(min(y)-1,max(y)+2)]
        variants.extend(('\n'.join(s),'\n'.join(reversed(s))))
        cells={(j,-i) for i,j in cells}
    return sha(min(variants).encode('ascii'))
def distance(a,pos):
    queue=collections.deque([pos]);dist={pos:0}
    while queue:
        start=queue.popleft()
        for v in a.moves(start):
            if v not in dist:dist[v]=dist[start]+1;queue.append(v)
    return dist
def classify(row):
    task=row['task_id']
    require(sha(pack([row['grid'],row['fuel'],row['health']]))==task and
          row['geometry']==shape(row['grid']) and row['name'].startswith('svc1-train-'),'wrong training identity')
    a=Arena(row);need=row['required']
    before=distance(a,a.a);basic=before[a.b];best=a.least(basic)
    require((basic,best)==(row['shortest'],row['feasible_length']),'length '+task)
    # Verify service function independently from the route geometry. Disable each reset but leave the road.
    off={}
    for flag in ('F','R','FR'):
        probe=Arena(row)
        for z in flag:probe.map=probe.map.replace(z,'.')
        off[flag]=probe.least(basic)
    require(set(need)=={k for k in 'FR' if off[k]is None} and bool(need)==(off['FR']is None)==(basic<best),'necessity '+task)
    reserve=dict(F=row['fuel'],R=row['health']*2)
    require({k for k,r in reserve.items()if basic>r}==set(need),'service deadline')
    if len(need)==2:
        first,next_=need
        # Prove no order reversal can make the first required service in time, even with ideal travel.
        first_sites=[i for i,k in enumerate(a.map)if k==first];other=[i for i,k in enumerate(a.map)if k==next_]
        reverse=min((before[j]+d[i]for j in other if j in before for d in [distance(a,j)]for i in first_sites if i in d),default=a.limit+1)
        require(reverse>reserve[first],'other order could fit '+task)
    return dict(shortest=basic,minimum=best,required=need,without=off,excess=best-basic,geometry=row['geometry'])
def check():
    for p,h in (REG|PIN).items():require(digest(p)==h,name(p))
    require(digest(A/'manifest.json')==read(A/'seal.json')['manifest'] and read(A/'manifest.json')['files'][name(BANK)]['sha256']==REG[BANK],'pre-training bank')
    v=read(SIDE/'verified.json');ids=read(SIDE/'eligibility.json')
    require(v['cert']==REG[SIDE/'eligibility.json']and v['registration']==PIN[SIDE/'registration.json']and set(ids)=={'pilot','shapes'},'admission file')
    require(len(set(ids['pilot']))==len(ids['pilot'])==240 and set(ids['pilot'])<=set(read(X/'checks/training-ids.json')['native']),'native pilot')
    require(len(set(ids['shapes']))==len(ids['shapes'])==771 and all(re.fullmatch('[0-9a-f]{64}',x)for x in ids['shapes']),'shape set')
    require(read(TAIL/'verified.json')==dict(settings=REG[TAIL/'settings.json'],registration=PIN[TAIL/'registration.json']),'tail')
    opts=read(TAIL/'settings.json')
    require(set(opts)=={'T46','A47','S47','W48','N49','protocol'} and all(x['seed']==95002 for k,x in opts.items()if k!='protocol'),'late rules')
    return {name(p):h for p,h in (REG|PIN).items()}
def run():
    signed=check();data=read(BANK)
    require(list(data)==['through','return','both-through','both-return','skip'] and all(len(x)==200 for x in data.values()),'bands')
    dev=[json.loads(x)for x in (e(18)/'data/dev.jsonl').read_bytes().splitlines()]
    require(len(dev)==100 and all(r['name'].startswith('e18-dev-')for r in dev),'E-0018')
    forbidden={shape(r['grid'])for r in dev}
    require(forbidden.isdisjoint(read(SIDE/'eligibility.json')['shapes']),'side overlap with dev')
    details={};cnt=collections.Counter();sets=collections.defaultdict(collections.Counter)
    for k,items in data.items():
        for r in items:
            a=r['task_id']
            require(a not in details and r['family']=='svc1-'+k,'duplicate task')
            d=classify(r);details[a]=d;sets[k][d['required']or 'skip']+=1
            cnt.update(maps=1,detour=int(d['excess']>0),steps=d['minimum'],excess=d['excess'],two=int(len(d['required'])==2))
    forms={r['geometry']for r in details.values()}
    require(len(forms)==1000 and forms.isdisjoint(forbidden),'training overlap')
    result=dict(code=digest(HERE),source=signed,records=save(OUT/'maps.json',details),families=sets,counts=cnt,
                distinct=len(forms),dev_intersection=len(forms&forbidden),native_pilot=240,permitted_shapes=771,
                scope='Training and E-0018 only. Presence of a service does not imply an obligatory detour. No inference on performance.')
    save(OUT/'verified.json',result);print(name(OUT),cnt,dict(sets))
if __name__=='__main__':run()
