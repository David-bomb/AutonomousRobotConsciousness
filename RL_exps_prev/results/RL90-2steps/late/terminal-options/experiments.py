"""Frozen prefix cohorts and full starts; report every terminal branch."""
import argparse,json
from hashlib import sha256
from banks import HERE,save
from trials import anchors,maps,batch,from_base,records,configuration

def training(path):
    if path.exists():return json.loads(path.read_bytes())
    items=anchors('latefit');fail=[r for r in items if r['group']=='natural_loss'];good=[r for r in items if r['group']=='natural_success']
    paired=[r for pair in zip(fail,good) for r in pair];save(path,paired);return paired

def starts(split):
    old={};snapshot=HERE/'cal-full.jsonl'
    if split=='cal' and snapshot.exists():
        for row in map(json.loads,snapshot.read_bytes().splitlines()):old[row['geometry']]=row['runs']['parent']
    result=[]
    for i,r in enumerate(maps(split)):
        a=dict(split=split,index=i,geometry=r['geometry'],group='from_A',step=0,prefix='');ref=old.get(r['geometry'])
        if ref:a.update(expected=ref['actions'],outcome=ref['outcome'])
        result.append(a)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('output');p.add_argument('names',nargs='+');p.add_argument('--limit',type=int,default=10000);p.add_argument('--offset',type=int,default=0);p.add_argument('--one',action='store_true');a=p.parse_args()
    if a.split in ('first','second'):
        seal=json.loads((HERE/'freeze.json').read_bytes());assert a.names==[seal['policy']]
        assert configuration(a.names[0])==seal['config'] and all(sha256((HERE/n).read_bytes()).hexdigest()==h for n,h in seal['runtime'].items())
        assert sha256((HERE/(a.split+'-train.jsonl')).read_bytes()).hexdigest()==seal['held_banks'][a.split]
    if a.split=='fit':items=training(HERE/'advanced-anchors.json')
    elif a.split=='fitApaired':
        rr=records('fit');selections=training(HERE/'advanced-anchors.json');controls=list(dict.fromkeys(s['geometry'] for s in selections if s['group']=='natural_success'));chosen=[r for r in rr if r['late_failure']];other=[r for g in controls for r in rr if r['geometry']==g];
        interleaved=[r for pair in zip(chosen,other) for r in pair];tail=other[min(len(chosen),len(other)):];items=[from_base('fit',r,0,'from_A') for r in interleaved+tail]
    elif a.split in ('fitA','originalA'):
        split=a.split[:-1];items=[from_base(split,r,0,'from_A') for r in records(split)]
    else:items=starts(a.split)
    batch(a.output,items[a.offset:a.offset+a.limit],a.names,a.one)

if __name__=='__main__':main()
