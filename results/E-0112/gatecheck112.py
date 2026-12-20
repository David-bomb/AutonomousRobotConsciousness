"""H-20. Check a failed endpoint entry test without changing the prior rule or any checkpoint."""
from scope112 import *
import collections,zlib
sys.path.insert(0,str(D))
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level
from maze.grid import wave
OUT=X/'checks/endpoint-review'/digest(Path(__file__))[:10]
REJECT=X/'roads/endpoint-bank'
OLD=X/'checks/roads-gates/endpoint'/digest(X/'roads112.py')[:10]
SOURCES=X/'layout'
def paired(root):
    h=digest(root/'registration.json');pair=[]
    for arm in 'AB':
        v=read(root/arm/'done.json')
        require(v==read(root/'sync'/arm/'complete.json') and v['registration']==h and v['encoded']==digest(root/arm/'data.z'),'receipt')
        pair.append(v)
    data=zlib.decompress((root/'A/data.z').read_bytes())
    require(pair[0]==pair[1] and sha(data)==pair[0]['raw'],'two independent materials')
    return json.loads(data),pair[0]
def env_of(r):
    require('train' in r['name'],'scope')
    return Environment(Level.parse('\n'.join([r['name'],str(r['fuel'])+' '+str(r['health']),*r['grid']])))
def physical(r,rec):
    env=env_of(r);seen={};loop=None;bumps=0;bad=None
    dist={p:d for p,d,_ in wave(env.level.grid,[env.level.goal])}
    shortest=dist[env.position]
    for j,c in enumerate(rec['commands']):
        v=env.view
        state=(v.memory,v.window,v.position,v.dx,v.dy,v.last_move,v.moved,v.fuel_distance,v.repair_distance)
        if state in seen:
            if loop is None:loop=j-seen[state]
            require(c==rec['commands'][seen[state]],'same view changed action')
        seen.setdefault(state,j)
        before=dist[env.position]
        env.step(tuple(Move)[int(c)])
        if not env.moved:bumps+=1
        if bad is None and dist[env.position]+1!=before:bad=j+1
        require((env.status!=Status.RUNNING)==(j+1==len(rec['commands'])),'terminal')
    require((env.status.name,env.steps,env.refuels,env.repairs,bumps)==tuple(rec[k] for k in ('status','steps','refuels','repairs','bumps')),'counter')
    require(bool(rec['success'])==(env.status==Status.SUCCESS) and rec['shortest']==r['feasible_length'] and shortest<=rec['shortest'],'distance')
    return dict(first_nonprogress=bad,bumps=bumps,cycle=loop,geometric=shortest,physical=rec['shortest'],won=rec['success'],first=int(rec['commands'][0]))
def main():
    z,facts=paired(REJECT)
    require(not facts['detail']['gate'] and (REJECT/'STOP').exists() and not (REJECT/'verified.json').exists(),'failed gate control')
    v,d=paired(SOURCES)
    old=read(OLD/'verified.json')
    require(digest(OLD/'tapes.z')==old['tape'] and digest(OLD/'result.json')==old['result'],'old tapes')
    base=json.loads(zlib.decompress((OLD/'tapes.z').read_bytes()))
    stamp=save(OUT/'registration.json',dict(same=facts,previous=old,maps=d['raw'],proof=digest(REJECT/'STOP'),source=digest(Path(__file__)),
              engine={k:digest(D/'maze'/(k+'.py')) for k in ('grid','levels','interface','environment','memory')},
              criteria='d2 win >= .8 and improved >= .35 both prefix and suffix. No changes.'))
    native={r['task_id']:r for r in v['family']['native']}
    require(len(native)==960 and z['width']==11 and len(z['parents'])==10,'coverage')
    rows={r['task_id']:r for rs in z['bank'].values()for r in rs}
    require(len(rows)==1100,'distinct endpoints')
    oldrows={r['name']:r for data in base.values()for r in data}
    newrows={r['name']:r for data in z['gate_tape'].values()for r in data}
    require(len(oldrows)==len(newrows)==1100 and set(oldrows)==set(newrows),'same maps')
    details={};bands=collections.defaultdict(collections.Counter)
    for family,parents in z['parents'].items():
        require(len(parents)==z['width'],'family')
        for p in parents:
            tid=p['native'];orig=native[tid]
            proof=z['witness'][tid];path=proof['route']
            for side in ('prefix','suffix'):
                for j,k in enumerate(p[side]):
                    r=rows[k];n=proof['lengths'][j]
                    require(r['parent']==orig['name'] and r['geometry']==orig['geometry']==p['parent'] and r['family']==family,'paired metadata')
                    require((r['fuel'],r['health'])==(orig['fuel'],orig['health']) and r['shortest']==r['feasible_length']==n,'same resources')
                    require((0 if j==0 else 2**j)<n<=2**(j+1),'interval')
                    require(''.join(r['grid']).translate({65:46,66:46})==''.join(orig['grid']).translate({65:46,66:46}),'geometry')
                    route=path[:n] if side=='prefix' else path[-n:]
                    env=env_of(r)
                    for c in route:env.step(tuple(Move)[int(c)])
                    require(env.status==Status.SUCCESS and env.steps==n,'witness')
                    a,b=[physical(r,m[r['name']]) for m in (oldrows,newrows)]
                    details[k]=dict(name=r['name'],parent=tid,side=side,n=n,old=a,now=b)
                    for key in [side+'-d'+str(2**(j+1))]+([side+'-exact'+str(n)] if j==0 else []):
                        bands[key].update(rows=1,old=a['won'],now=b['won'],lost=int(a['won'] and not b['won']),gained=int(b['won'] and not a['won']),
                                   wrong_first=int(not b['won']and b['first_nonprogress']==1),hit=int(not b['won'] and b['bumps']>0),
                                   cycle=int(not b['won'] and b['cycle'] is not None),no_progress=int(b['first_nonprogress']==1),shorter=int(n>b['geometric']))
    require(len(details)==1100,'coverage')
    for s in ('prefix','suffix'):
        for j in (2,4,8,16,32):
            label='d'+str(j)
            for phase,proof in (('old',read(OLD/'result.json')),('now',facts['detail'])):
                require(proof['wins'][s][label]==bands[s+'-'+label][phase],'aggregate')
        require(bands[s+'-d2']['now']==85 and (85-facts['detail']['wins'][s]['native'])/110>=.35,'actual failing premise')
    save(OUT/'verified.json',dict(registration=stamp,reviewed=len(details),entry=False,maps=save(OUT/'cases.json',details),bands=bands))
    print(name(OUT),{k:v for k,v in bands.items() if k.endswith('d2')})
if __name__=='__main__':main()
