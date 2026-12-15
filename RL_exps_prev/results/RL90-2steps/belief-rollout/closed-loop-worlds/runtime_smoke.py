"""Cold-load the published ABI using independent real public observation pairs and precomputed decisions."""
import argparse,hashlib,json,zipfile
import numpy as np
from core import HERE,MOVES,make_environment,pack,save,unpack
import analysis as A
def build():
    choices=[[],[]];pub={c['id']:c for c in A.read('public.json')};records=A.load('train')
    for r in sorted(records,key=lambda r:hashlib.sha256(('smoke'+r['id']).encode()).digest()):
        z=pub[r['id']];active=r['signed'][3]>=.5
        if z['step']>0 and len(choices[int(active)])<16:choices[int(active)].append((z,active))
    rows=[]
    with zipfile.ZipFile(HERE/'actual-traces.zip') as archive:
        for group in choices:
            for c,active in group:
                k=f'{c["index"]:05}';r=json.loads(archive.read('maps/'+k+'.json'));base=json.loads(archive.read('parent/'+k+'.json'));aa=bytes.fromhex(base['actions']);e=make_environment(r);hist=(None,None)
                for t in range(c['step']):
                    before=e.view;old=hist;hist=(before.fuel_distance,before.repair_distance);e.step(MOVES[aa[t]])
                obs,h=unpack(c['obs']);assert e.view==obs and hist==h
                rows.append(dict(id=c['id'],sequence=[pack(before,old),c['obs']],expected=c['alternative'] if active else c['own'],changed=bool(active)))
    save(HERE/'smoke-observations.json',rows)
def check():
    from belief_rollout_entry import load
    blob=(HERE/'h24-selection.json').read_bytes();observations=A.read('smoke-observations.json');count=0
    for row in observations:
        model=load(blob);(first,_),(last,h)=map(unpack,row['sequence']);model.scores(first)
        assert model.pair==h and int(model.scores(last).argmax())==row['expected'];count+=int(row['changed'])
    print('ordinary independent pairs:',len(observations),'changed:',count,'sha256:',hashlib.sha256(blob).hexdigest(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('build','check'));a=p.parse_args();(build if a.mode=='build' else check)()
