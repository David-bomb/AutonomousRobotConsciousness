"""Cold normal ABI on a designated 100-map bank; check every chosen action against recorded runs."""
import argparse,json,sys
from pathlib import Path
from hashlib import sha256
from banks import HERE,lines,save,digest
from physical import env,MOVES,Status
from fuel_entry import load
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['first','second'],default='first',nargs='?');arg=p.parse_args().bank
    rr=lines(HERE/(arg+'-maps.jsonl'));f=json.loads((HERE/'freeze.json').read_bytes());reference=lines(HERE/('held-'+arg+'.jsonl'));controllers={name:load((HERE/('ordinary-selection.json' if name=='ordinary' else 'selection.json')).read_bytes()) for name in ('family','ordinary')};result=[];n={name:0 for name in controllers}
    for i,r in enumerate(rr):
        row={}
        for name,c in controllers.items():
            ref=reference[i]['trips'][name+'-'+f['preset']];e=env(r);aa=bytearray();baseline=bytes.fromhex(ref['actions'])
            while e.status==Status.RUNNING:
                a=int(c.scores(e.view).argmax());assert a==baseline[len(aa)],(arg,i,name,len(aa));aa.append(a);e.step(MOVES[a])
            assert len(aa)==len(baseline) and e.status.name==ref['outcome'];n[name]+=len(aa);row[name]=[e.status.name,aa.hex()]
        result.append(dict(index=i,geometry=r['geometry'],arms=row))
        if i%10==0:print('smoke',arg,i,flush=True)
    dest=HERE/('smoke-'+arg+'.jsonl');dest.write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in result),encoding='utf8',newline='\n');save(HERE/('smoke-'+arg+'.json'),dict(n=len(rr),actions=n,data=digest(dest),maps=digest(HERE/(arg+'-maps.jsonl')),freeze=digest(HERE/'freeze.json')))
if __name__=='__main__':main()
