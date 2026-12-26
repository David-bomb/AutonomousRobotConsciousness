"""Regenerate the scored legacy worlds strictly from the published historical source slice."""
import argparse,json,zipfile
from banks import P
import joint_model as J
def main(limit):
    count=0
    with zipfile.ZipFile(P/'legacy-sources.zip') as archive:
        for folder in ('historical','supplement'):
            for f in sorted((P/folder).glob('*.json')):
                r=json.loads(f.read_bytes());v,previous=J.core.unpack(r['obs']);z=r['prediction']
                assert J.w9(v,previous)==z['own'] and int(J.paired.original(v,previous,z['own'])[0])==z['alternative']
                pool=json.loads(archive.read('pools/'+f.name))['evidence']
                new=J.evaluate(v,previous,z['own'],z['alternative'],pool)
                del new['seconds'];del z['seconds'];assert new==z
                count+=1
                if limit and count>=limit:print(count);return
    print(count)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);main(p.parse_args().limit)
