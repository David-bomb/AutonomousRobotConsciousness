"""Full physical scale ablation with a common fixed operating point and prior exact route reuse."""
import json,os
from banks_delay import HERE,lines
from physical_delay import ride
from infer_delay import adjust
def main():
    rows=lines(HERE/'development-a-maps.jsonl');out=HERE/'runs-scale-development-a';out.mkdir(exist_ok=True)
    for i in [u+25*t for u in range(25) for t in range(4)]:
        dest=out/f'{i:03}.json'
        if dest.exists():continue
        row=rows[i];baseline=json.loads((HERE/'runs-oracle-development-a'/dest.name).read_bytes())['trips']['wave9'];tr={'wave9':baseline};missing=[]
        for scale in ('small','large'):
            p=HERE/('runs-student-'+scale+'-development-a')/dest.name
            if p.is_file():
                prev=json.loads(p.read_bytes());assert prev['geometry']==row['geometry'] and prev['trips']['wave9']['actions']==baseline['actions']
                tr.update({scale+'-'+arm:prev['trips'][arm+'-certain'] for arm in ('zero','dense')})
            else:missing.extend(scale+'-'+arm for arm in ('zero','dense'))
        if missing:
            def act(name,v,h,q):return adjust(name,'certain',v,h,q)
            tr.update(ride(row,missing,act,bytes.fromhex(baseline['actions'])))
        payload=dict(index=i,geometry=row['geometry'],tier=row['tier'],family=row['family'],trips=tr);tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(payload,separators=(',',':')));os.replace(tmp,dest)
    print('scale comparison complete',flush=True)
if __name__=='__main__':main()
