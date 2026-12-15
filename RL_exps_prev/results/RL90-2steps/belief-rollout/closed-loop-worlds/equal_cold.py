"""Apply the same numeric acceptance threshold to the prospective immediate-teacher ablation."""
import argparse,json,time
from core import HERE,save
from cold import ride
import analysis as A
def run(bank,offset,stride):
    spec=A.read('equal-threshold-freeze.json');rules={'immediate-same-threshold':dict(horizon=spec['horizon'],threshold=spec['threshold'])}
    maps=[json.loads(x) for x in (HERE/(bank+'-maps.jsonl')).read_bytes().splitlines()];folder=HERE/('equal-'+bank);folder.mkdir(exist_ok=True)
    order=[j+25*t for j in range(25) for t in (range(4) if j%2==0 else reversed(range(4)))]
    for i in order[offset::stride]:
        dest=folder/f'{i:03}.json'
        if not dest.exists():save(dest,ride(maps[i],rules))
def report():
    out={}
    for bank in ('pick','first','second'):
        rr=[];w=0;s=0;h=0;g=[];l=[];from_eq=[];to_eq=[]
        for i in range(100):
            x=A.read(f'cold-{bank}/{i:03}.json');e=A.read(f'equal-{bank}/{i:03}.json')
            assert e['geometry']==x['geometry'];base=x['arms']['wave9']['status']=='SUCCESS';short=e['arms']['immediate-same-threshold']['status']=='SUCCESS';long=x['arms']['H24']['status']=='SUCCESS'
            w+=base;s+=short;h+=long
            if base!=short:(g if short else l).append(i)
            if short!=long:(from_eq if long else to_eq).append(i)
        out[bank]=dict(wave9=w,H1_same=s,H24=h,H1_vs_wave9_gain=g,H1_vs_wave9_loss=l,H24_vs_H1_gain=from_eq,H24_vs_H1_loss=to_eq)
    save(HERE/'equal-cold-assessment.json',out);print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('run','report'));p.add_argument('bank',nargs='?');p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args();run(a.bank,a.offset,a.stride) if a.mode=='run' else report()
