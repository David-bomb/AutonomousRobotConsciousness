"""Separate prospective release gate for the predeclared direct imaginary terminal-return rule."""
import argparse,hashlib,json
from core import HERE,save
from cold import ride
import analysis as A
def freeze():
    result=A.read('terminal-assessment.json')['held'];assert result['prospective']
    short,long=A.read('terminal-rule.json')['rules']
    out=dict(arms={'immediate':dict(horizon=1,threshold=short['threshold']),'terminal':dict(horizon='terminal',threshold=long['threshold'])},held=hashlib.sha256((HERE/'terminal-assessment.json').read_bytes()).hexdigest(),registered=hashlib.sha256((HERE/'terminal-plan.json').read_bytes()).hexdigest())
    dest=HERE/'terminal-prospective-freeze.json'
    if dest.exists():assert A.read(dest.name)==out
    else:save(dest,out)
    save(HERE/'terminal-selection.json',out['arms']['terminal'])
def run(bank,offset,stride):
    rules=A.read('terminal-prospective-freeze.json')['arms'];maps=[json.loads(x) for x in (HERE/(bank+'-maps.jsonl')).read_bytes().splitlines()]
    folder=HERE/('terminal-cold-'+bank);folder.mkdir(exist_ok=True);order=[j+25*t for j in range(25) for t in (range(4) if j%2==0 else reversed(range(4)))]
    for i in order[offset::stride]:
        dst=folder/f'{i:03}.json'
        if not dst.exists():save(dst,ride(maps[i],rules))
def report(bank):
    rows=[]
    for i in range(100):
        base=A.read(f'cold-{bank}/{i:03}.json');term=A.read(f'terminal-cold-{bank}/{i:03}.json');assert base['geometry']==term['geometry']
        rows.append(dict(index=i,geometry=base['geometry'],wave9=base['arms']['wave9']['status'],**{k:v['status'] for k,v in term['arms'].items()}))
    s={}
    for key in ('immediate','terminal'):
        win=[r for r in rows if r[key]=='SUCCESS'];w=[r['index'] for r in win if r['wave9']!='SUCCESS'];l=[r['index'] for r in rows if r['wave9']=='SUCCESS' and r[key]!='SUCCESS']
        s[key]=dict(success=len(win),gains=w,losses=l,net=len(w)-len(l))
    save(HERE/('terminal-cold-'+bank+'-results.json'),s);print(bank,s)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','run','report'));p.add_argument('bank',nargs='?');p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='report':report(a.bank)
    else:run(a.bank,a.offset,a.stride)
