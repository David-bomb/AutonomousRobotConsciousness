"""Retain unmodified real paired traces and starting maps that underlie the measurements."""
import json,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent;s=p.parents[1]/'diplom-rl90/survey';d=Path('C:/Users/David/University/Diplom')
source=d/'results/E-0016/sequence/spatial/large.jsonl'
def put(z,name,data):
    item=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
    item.compress_type=zipfile.ZIP_DEFLATED
    z.writestr(item,data,compresslevel=4)
def main():
    with zipfile.ZipFile(p/'actual-traces.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for i,line in enumerate(source.open('rb')):
            if i>=1600:break
            dest=s/'capacity-causal-data'/f'{i:05}.json';raw=dest.read_bytes();child=json.loads(raw)
            if child['branches']:
                row=json.loads(line);key=f'{i:05}'
                put(z,f'maps/{key}.json',line);put(z,f'causal/{key}.json',raw)
                put(z,f'parent/{key}.json',(s/'router-trips'/(row['name']+'.0.json')).read_bytes())
        for f in [s.parent/'capacity-causal-plan.json',s/'capacity-causal-audit.json']:
            put(z,'provenance/'+f.name,f.read_bytes())
    print('packed',p.joinpath('actual-traces.zip').stat().st_size)
if __name__=='__main__':main()
