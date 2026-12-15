"""Freeze source bytes, training ancestry, rules, and evaluation runner before any new ride."""
from itertools import product
from pathlib import Path
import json,os
from priority_banks import HERE,DEST,DIP,RUN,SEEDS,OLD,put,sha
import priority_policy as P
def lock():
    bank=json.loads((HERE/'banks.json').read_bytes());assert bank['own_union']==800
    w9=RUN/'wave9/seal.json';cf=RUN/'mandatory-descent/critical-fuel';slope=cf/'freeze.json'
    comp,public_f=P.components();expected=comp.verify_sources();spec=json.loads(P.C.read_bytes());assert expected==spec['sources'] and spec['entry']==sha(Path(comp.__file__))
    cfg={'mode':'F-first','slope_mode':'slope','sources':{'W9':sha(P.W),'F':sha(P.F),'C':sha(P.C)}};put(HERE/'weights.json',cfg)
    files={};extra={}
    def bind(table,p,h=None):
        p=p.resolve();actual=sha(p);assert h is None or h==actual,(p,h,actual)
        key=os.path.relpath(p,DEST).replace(os.sep,'/');assert table.get(key,actual)==actual;table[key]=actual
    for p in [w9,*[RUN/n for n in comp.SOURCES]]:
        meta=json.loads(p.read_bytes());bind(files,p)
        for k,h in meta.get('files',{}).items():bind(files,p.parent/k,h)
        for k,h in meta.get('parent_files',{}).items():bind(files,DIP/k,h)
        for k,h in meta.get('extra_train',{}).items():bind(extra,p.parent/k,h)
    src=json.loads(slope.read_bytes());bind(files,slope)
    for k,h in src['own'].items():bind(files,cf/k,h)
    for k,h in src['parents'].items():bind(files,DIP/k,h)
    for p in [P.W,P.F,P.C,Path(comp.__file__),RUN/'survey/fuel_gate.py',RUN/'geodesics/geodesic-fuel/common.py',*list((DIP/'maze').glob('*.py'))]:bind(files,p)
    for p in [*sorted(cf.glob('bank-*.jsonl')),*(RUN/'capacity-filter/paired-history'/f for f in ['hold-1.jsonl','hold-2.jsonl','causal.jsonl']),*(RUN/'belief-rollout/closed-loop-worlds'/f for f in ['pick-maps.jsonl','first-maps.jsonl','second-maps.jsonl']),*sorted((RUN/'composition-hold').glob('block-*.jsonl')),*sorted((RUN/'transfer-banks-88').glob('block-*.jsonl'))]:bind(extra,p)
    P.load((HERE/'weights.json').read_bytes())
    for w,f,c in product(range(8),repeat=3):
        outputs=P.decisions(w,f,c);assert outputs[:3]==(w,f,c) and outputs[3]==(f if f!=w else c) and outputs[4]==(c if c!=w else f)
        assert (outputs[3]!=outputs[4])==(f!=w and c!=w and f!=c)
    files.update({n:sha(HERE/n) for n in ['priority_policy.py','weights.json']})
    put(HERE/'seal.json',dict(entry='priority_policy',weights='weights.json',pythonpath=['.'],files=dict(sorted(files.items())),extra_train=dict(sorted(extra.items()))))
    names=['registration.md','banks.json','geometry.txt','priority_policy.py','priority_banks.py','priority_lock.py','priority_drive.py','priority_verify.py','weights.json','seal.json']
    put(HERE/'lock.json',dict(primary='F-first',secondary='C-first',thresholds=dict(primary_net=4,primary_min_block=0,rep_net=4,rep_min_block=-4,dev=87),composition=cfg['sources']['C'],slope=cfg['sources']['F'],no_refit=True,inputs='stock Observation and the two previous true sensor readings',logic_truth_table=512,files={n:sha(HERE/n) for n in names},banks={s:sha(HERE/f'bank-{s}.jsonl') for s in SEEDS}))
if __name__=='__main__':lock()
