"""E-0018 only. Independent physical replay of the saved 100 rides, no policy call.
Compare every setting at its declared measurement, including paired gains and losses.
"""
from scope112 import *
import walkproof112 as rules,csv,collections
C=collections.Counter
HERE=Path(__file__)
OUT=X/'checks/physical-dev'/digest(HERE)[:10]
DEV=e(18)/'data/dev.jsonl'
OLD=F/'service-diagnosis-dev-20261215/required-dev.csv'
LABELS=e(110)/'paired/aligned/M1.json'
HEAD='grpo-g4-grpo-s95002-retry-16-groups-131072'
class Dev:
    moves=rules.Arena.moves
    mask=rules.Arena.mask
    distance=rules.Arena.distance
    least=rules.Arena.least
    def __init__(self,row):
        require(row['name'].startswith('e18-dev-')and set(row)=={'name','family','grid','fuel','health'},'not a dev map')
        g=row['grid'];self.row=row
        self.w=len(g[0]);self.h=len(g);self.n=self.h*self.w
        require(all(len(s)==self.w and set(s)<=set('#.ABFR')for s in g),'grid')
        self.p=self.w+2;rim='#'*self.p
        self.map=rim+''.join('#'+s+'#'for s in g)+rim
        require(self.map.count('A')==self.map.count('B')==1,'geometry')
        self.a=self.map.index('A');self.b=self.map.index('B');self.fuel=row['fuel'];self.health=row['health']
        self.edges={};self.vis={};self.limit=8*self.n
        self.direct=self.distance();self.real=self.least(self.direct)
        require(0<self.direct<=self.real,'route')
        self.skill='optional' if self.direct<=min(self.fuel,2*self.health) else 'on_path' if self.real==self.direct else 'detour'
def panel():
    require(digest(DEV)==read(A/'manifest.json')['files'][name(DEV)]['sha256'],'dev hash')
    require(digest(OLD)==read(LABELS)['labels'],'historic labels')
    labels={v['Карта dev']:v['Условие']for v in csv.DictReader(OLD.read_text('utf-8-sig').splitlines(),delimiter=';')if v['Модель']=='M1'}
    cards=[json.loads(line)for line in DEV.read_bytes().splitlines()]
    result={x['name']:Dev(x)for x in cards}
    require(len(cards)==len(result)==100 and C(labels.values())=={'on_path':77,'detour':8},'panel')
    mismatch={n:(g.skill,labels.get(n))for n,g in result.items()if labels.get(n,'optional')!=g.skill}
    save(OUT/'panel.json',dict(dev=digest(DEV),labels=digest(OLD),check=digest(HERE),dependencies=[digest(Path(v.__file__))for v in (rules,sys.modules[rules.Arena.__module__])],
        disagreements=mismatch,distances={n:[g.direct,g.real,g.skill]for n,g in result.items()}))
    require(not mismatch,'class disagreement '+str(mismatch))
    return result
def compare(before,after):
    a=set(before['wins']);b=set(after['wins'])
    return dict(new=sorted(b-a),lost=sorted(a-b),same_wins=len(a&b),
                changed_commands=sum(before['commands'][n]!=v for n,v in after['commands'].items()))
def one(base,tag,arena):
    root=X/base
    views=[]
    for arm in 'AB':
        file=root/arm/tag/'dev.json';v=read(root/'sync'/arm/(tag+'-dev.json'))
        receipt=read(root/'sync'/arm/(tag+'.json'))
        require(receipt['weights']==v['weights'] and digest(file)==v['tape'],'binding '+tag)
        views.append((v,receipt['key'],read(file)))
    require(views[0]==views[1],'dev A/B')
    sig,end,records=views[0]
    require(len(records)==100 and {z['name']for z in records}==set(arena),'coverage')
    out={};frequency=C();wins=[];summary=C();total=0.
    for r in records:
        n=r['name'];g=arena[n]
        hit=rules.audit(g,r,(g.direct,g.real));summary.update(hit)
        if hit['success']:wins.append(n);frequency[g.skill]+=1
        total+=r['actual_return'];out[n]=sha(r['commands'].encode('ascii'))
    require([summary[k]for k in ('success','steps','bumps')]==[sig[k]for k in ('wins','steps','bumps')],'derived outcome')
    return dict(score=len(wins),wins=sorted(wins),commands=out,observed=summary,
                by_skill={k:frequency[k]for k in ('optional','on_path','detour')},returns=total,receipt=end,report=sig)
def targets(folder):
    root=X/folder;r=read(root/'registration.json');spec=r['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'end '+folder)
    if 'sites'in spec:return [f"{spec.get('label',spec.get('stage'))}-{v}" for v in spec['dev']]
    if 'measure'in spec:return [spec['name']+'-'+str(v)for v in spec['measure']]
    raise ValueError('unsupported '+folder)
def run(names):
    arena=panel();baseline=one('head',HEAD,arena)
    save(OUT/'baseline.json',baseline)
    for folder in names:
        require(re.fullmatch(r'(?:cross|online|nominal-effect/online|nominal-effect/offline|preparations)/[A-Za-z0-9-]+',folder),'folder')
        result={};previous=baseline
        for key in targets(folder):
            curr=one(folder,key,arena);result[key]=dict(data=curr,from_D25=compare(baseline,curr),prior=compare(previous,curr))
            previous=curr
        require(result,'no dev')
        save(OUT/(folder+'.json'),dict(panel=digest(OUT/'panel.json'),source=digest(X/folder/'verified.json'),records=result))
        print(name(OUT),folder,[(v['data']['score'],v['data']['by_skill']['detour'])for v in result.values()],flush=True)
if __name__=='__main__':run(sys.argv[1:])
