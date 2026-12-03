"""Rank complete paired calibration starts and freeze the actual controller before either hundred."""
import argparse,sys
from banks import HERE,save
from compare import compare
from freeze_entry import main as freeze
from trials import configuration

def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');a=p.parse_args();scores=compare(a.files);save(HERE/'cal-comparison.json',scores)
    longest=max(s['n'] for s in scores.values());eligible=[n for n,s in scores.items() if n!='parent' and s['n']==longest and s['edited']>0]
    # An inert copy of the parent would tie every draw and would provide no independent test.
    rank=sorted(eligible,key=lambda n:(-scores[n]['objective'],-scores[n]['rescued'],len(str(configuration(n))),n));assert longest==200 and rank
    name=rank[0];save(HERE/'choice.json',dict(candidate=name,rule='Complete 200-map calibration, at least one real changed trip. Rank by rescued - 1.7 lost, then rescues and configuration length.',
         ranking=[dict(name=n,**scores[n]) for n in rank],source=a.files));print('selected',name,scores[name],flush=True)
    files=['registration.json','bank-audit.json','causal.summary.json','evolution.json','tree-evolution.json','choice.json','cal-comparison.json']
    for n in ('effect-fit.json','risk-fit.json','hybrid-fit.json','frontier-evolution.json'):
        if (HERE/n).exists():files.append(n)
    sys.argv=['freeze_entry.py',name,*files];freeze()
if __name__=='__main__':main()
