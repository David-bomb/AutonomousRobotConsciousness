"""L-05. Inspect both committed first states nearest diagnostic interruption. No training or inference."""
import receipts112 as proof
from scope112 import *
import sys
ROOT=X/'checks/gpu-slot'/digest(Path(__file__))[:10]
TAG='grpo-g16-grpo-s95003-262144'
PIN='082716b5908bc1f4072ff8577bf5c9e3789a908ed0a995fbd529986586aae1fe'
INERTIA=X/'checks/zero-momentum'/digest(X/'inertia112.py')[:10]
BASE=X/'first'
def audit(mode):
    proof.torch.set_num_threads(1)
    require(mode in ('initial','final'),'mode')
    require(digest(INERTIA/'registration.json')==PIN,'diagnostic registration')
    arms={};blobs={};audit={}
    for s in 'AB':
        a={}
        r,m,t,w=proof.checked(BASE,s,TAG,a)
        arms[s]=(r,sha(t),m['identity'],m['end']);blobs[s]=m['state'];audit[s]=a
        require(m['end']['commands']==262729 and m['end']['groups']==381 and m['end']['updates']==11292,'amount')
    require(arms['A']==arms['B'] and r['key']=='3d6ef3ccce35e5c5d437daf06703bc0bc9287a267aed6c862d217c7ab7ea2b55','pair')
    rec=dict(inspector=digest(Path(__file__)),validator=digest(Path(proof.__file__)),diagnostic=PIN,
        witness=arms['A'],bytes_state=blobs,inspection=audit)
    if mode=='initial':
        require(not (INERTIA/'verified.json').exists(),'already complete')
        save(ROOT/'partial.json',rec)
    else:
        require(digest(ROOT/'partial.json')==sha(pack(rec)),'the witness was changed')
        reg=digest(BASE/'registration.json')
        require(read(BASE/'verified.json')['registration']==reg,'batch incomplete')
        require(read(INERTIA/'verified.json')['registration']==PIN,'not same M-21')
        save(ROOT/'verified.json',dict(earlier=digest(ROOT/'partial.json'),cohort=digest(BASE/'verified.json'),
             inertia=digest(INERTIA/'verified.json'),registration=reg))
    print(mode,name(ROOT),r['key'],m['end'],flush=True)
if __name__=='__main__':audit(sys.argv[1])
