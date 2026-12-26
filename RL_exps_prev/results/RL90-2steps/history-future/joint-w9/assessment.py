"""Preserve per-map comparisons, borderline decisions and selected examples including harms."""
import json,math
from collections import Counter
from banks import P,sha,write
from analysis_joint import MODES,accepted,actual
def read(n):return json.loads((P/n).read_bytes())
def mcnemar(x,y):
    n=x+y
    return min(1.,2*sum(math.comb(n,k) for k in range(min(x,y)+1))/2**n) if n else 1.
def comp(rows,a,b):
    gain=[r['geometry'] for r in rows if r['arms'][a]['status']=='SUCCESS' and r['arms'][b]['status']!='SUCCESS']
    loss=[r['geometry'] for r in rows if r['arms'][b]['status']=='SUCCESS' and r['arms'][a]['status']!='SUCCESS']
    return dict(gains=gain,losses=loss,net=len(gain)-len(loss),exact_p_two_sided=mcnemar(len(gain),len(loss)))
def examples():
    out={}
    for folder in ('historical','supplement','new-scores'):
        rows=[json.loads(f.read_bytes()) for f in sorted((P/folder).glob('*.json'))];details={}
        categories={'joint-gains':lambda r:accepted(r,'joint-H24',4) and actual(r)>0,
                    'joint-losses':lambda r:accepted(r,'joint-H24',4) and actual(r)<0,
                    'joint-missed-gains':lambda r:not accepted(r,'joint-H24',4) and actual(r)>0,
                    'disagree-H1':lambda r:accepted(r,'joint-H24',4)!=accepted(r,'strict-H1',4),
                    'disagree-old':lambda r:accepted(r,'joint-H24',4)!=accepted(r,'old',4),
                    'disagree-phase':lambda r:accepted(r,'joint-H24',4)!=accepted(r,'strict-both-H24',4),
                    'raw-only':lambda r:accepted(r,'raw-H24',4) and not accepted(r,'joint-H24',4)}
        for name,test in categories.items():
            sample=[r for r in rows if test(r)]
            details[name]=[dict(id=r['id'],geometry=r['geometry'],step=r['step'],parent=r['parent'],alternative=r['changed'],
                            scores=r['prediction']['scores']['4'],actions=r['prediction']['actions']['4'],surviving_worlds=r['prediction']['supported']) for r in sample]
        out[folder]=details
    write(P/'counterexamples.json',out)
def main():
    from rank_audit import main as summarize_ranking
    from tail_check import main as verify_teacher
    if not (P/'tail-lattice-audit.json').exists():verify_teacher()
    summarize_ranking();gate=read('physical-gate.json');examples();docs={}
    if gate['prospective']:
        all_rows=[]
        for bank in ('pick','first','second'):
            rows=[json.loads(f.read_bytes()) for f in sorted((P/('physical-'+bank)).glob('*.json'))];assert len(rows)==100
            if bank!='pick':all_rows+=rows
            docs[bank]=dict(counts={m:sum(r['arms'][m]['status']=='SUCCESS' for r in rows) for m in MODES},
                by_tier={t:{m:sum(r['arms'][m]['status']=='SUCCESS' for r in rows if r['tier']==t) for m in MODES} for t in sorted({r['tier'] for r in rows})},
                vs={m:comp(rows,'joint-H24',m) for m in MODES})
        docs['fresh']=dict(counts={m:sum(r['arms'][m]['status']=='SUCCESS' for r in all_rows) for m in MODES},
            vs={m:comp(all_rows,'joint-H24',m) for m in MODES})
    promoted=gate['prospective'] and docs['fresh']['vs']['wave9']['net']>=4 and all(docs[b]['vs']['wave9']['net']>=0 for b in ('first','second'))
    write(P/'results.json',dict(physical_gate=gate,promotion=promoted,physical=docs,preregistration=sha(P/'protocol.json')))
    print('summary',gate,promoted,flush=True)
if __name__=='__main__':main()
