"""Drive independently installed public APIs from reset and compare complete score choices and tapes."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import argparse,importlib,json,sys
from priority_banks import HERE,DEST,ES,RUN,panel,put
sys.path.insert(0,str(ES))
from es_drive import Environment,Status,level,end,Board,verify
import priority_policy as P
def fresh_components():
    w=importlib.import_module('results.RL90-2steps.wave9.first_combined').load(P.W.read_bytes())
    f=importlib.import_module('results.RL90-2steps.mandatory-descent.critical-fuel.control').Public(json.loads(P.F.read_bytes()),mode='slope')
    c=importlib.import_module('results.RL90-2steps.composition_entry').load(P.C.read_bytes())
    return w,f,c
def installed():
    file=DEST/'priority_policy.py';spec=spec_from_file_location('published_priority_policy',file);m=module_from_spec(spec);spec.loader.exec_module(m);return m
def verify_row(job):
    split,i,row=job;target=HERE/('abi-'+split);target.mkdir(exist_ok=True);p=target/f'{i:03}.json'
    if p.exists():return
    r=json.loads((HERE/('trips-'+split)/f'{i:03}.json').read_bytes());assert row.get('geometry')==r['geometry']
    by_path=defaultdict(list)
    for mode,key in r['arms'].items():by_path[key].append(mode)
    out={};summary=Counter();b=Board(row)
    for idx,modes in by_path.items():
        art=r['paths'][idx];expected=bytes.fromhex(art['actions']);proposed=bytes.fromhex(art['proposals']);assert len(proposed)==3*len(expected)
        module=installed();official=fresh_components();primary=module.load((DEST/'weights.json').read_bytes()) if 'F-first' in modes else None
        second=module.Controller('C-first') if 'C-first' in modes else None
        e=Environment(level(row),health_period=2);seq=bytearray()
        while e.status is Status.RUNNING:
            v=e.view;t=e.steps;w,f,c=[int(obj.scores(v).argmax()) for obj in official]
            assert tuple(proposed[t*3:t*3+3])==(w,f,c),(split,i,t)
            actual=dict(W9=w,F=f,C=c);actual['F-first']=f if w!=f else c;actual['C-first']=c if w!=c else f
            if primary is not None:assert P.MOVES.index(primary.choose(v))==actual['F-first']
            if second is not None:assert P.MOVES.index(second.choose(v))==actual['C-first']
            a=actual[modes[0]];assert all(actual[n]==a for n in modes) and a==expected[t]
            e.step(P.MOVES[a]);seq.append(a)
        assert seq==expected and end(e)==art['terminal'];verify(b,seq,end(e))
        summary['distinct_native_steps']+=len(seq);summary['component_score_vectors']+=3*len(seq);summary['logical_cold_episodes']+=len(modes);summary['logical_steps']+=len(seq)*len(modes)
        out[str(idx)]=dict(modes=modes,terminal=end(e),actions_sha256=sha256(seq).hexdigest(),proposal_bytes_sha256=sha256(proposed).hexdigest())
    put(p,dict(geometry=r['geometry'],checks=out,counts=summary))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['smoke','primary','replicate']);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    splits={'smoke':['201','202'],'primary':['301','302'],'replicate':['311','312','313','314','dev']}[a.stage]
    if a.stage=='replicate':assert json.loads((HERE/'primary-summary.json').read_bytes())['qualifies']
    with ProcessPoolExecutor(a.workers) as pool:
        for s in splits:
            tasks=[pool.submit(verify_row,(s,i,r)) for i,r in enumerate(panel(s))]
            for k,f in enumerate(as_completed(tasks),1):
                f.result()
                if k%25==0:print('ABI',s,k,flush=True)
if __name__=='__main__':main()
