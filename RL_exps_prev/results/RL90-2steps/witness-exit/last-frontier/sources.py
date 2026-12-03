"""Freeze only the 153 authorized natural paths and the director's selection and sample points."""
import zipfile
from base import *
def main():
    case=CORE/'late-reflection-sample.json';idx=read(case);raw=(P/'train-1600.jsonl').read_bytes().splitlines();audit={}
    with zipfile.ZipFile(P/'source-material.zip','w',compression=zipfile.ZIP_DEFLATED) as ar:
        def add(name,f):
            data=f.read_bytes();info=zipfile.ZipInfo(name,(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;ar.writestr(info,data);audit[name]=sha(f)
        add('sample.json',case)
        for i in sorted(map(int,idx)):
            r=json.loads(raw[i]);add(f'paths/{i:04}.json',CORE/'survey/router-trips'/(r['name']+'.0.json'))
            add(f'points/{i:04}.json',CORE/'survey/late-reflection-data'/f'{i:05}.json')
    write(P/'source-record.json',dict(archive=sha(P/'source-material.zip'),members=audit,training=sha(P/'train-1600.jsonl')))
if __name__=='__main__':main()
