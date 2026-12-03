"""Separate frozen policy bytes from geometric exclusion and new bank registration."""
import argparse,gzip,hashlib,importlib,json,re,shutil,sys
from collections import Counter
from common_run import *
configs={'raw-H24':'selection.json','joint-H24':'selection-joint.json','wave9':'selection-wave9.json'}
def lock():
    assert sha(OLD/'delivery.json')=='3411218d751276a443e6b88476167a902a0df4a226265b18a2f2f4290d06d982'
    prior=read(OLD/'freeze.json');assert sha(OLD/'freeze.json')=='c9d8583a75faeac56f37b49c3a4b012e55405ff0a07829216ff99ff5132b6f7f'
    specs={'entry.py':('joint_entry.py',prior['code']['joint_entry.py']),'joint_model.py':('joint_model.py',prior['code']['joint_model.py'])}
    for mode,name in configs.items():
        parent=prior['configs'][mode];specs[name]=(parent['file'],parent['sha'])
    for dest,(source,digest) in specs.items():
        assert sha(OLD/source)==digest
        if (P/dest).exists():assert sha(P/dest)==digest
        else:shutil.copy2(OLD/source,P/dest)
    weights={m:dict(file=n,sha256=sha(P/n)) for m,n in configs.items()}
    d=dict(parent_manifest=sha(OLD/'delivery.json'),parent_freeze=sha(OLD/'freeze.json'),protocol=sha(P/'protocol.json'),
           files={dst:dict(source=src,sha256=h) for dst,(src,h) in specs.items()},modes=weights,primary='raw-H24')
    if (P/'freeze.json').exists():assert read(P/'freeze.json')==d
    else:write(P/'freeze.json',d)
    print('freeze',sha(P/'freeze.json'),flush=True)
def fingerprints(p):
    raw=p.read_bytes()
    if p.name.endswith('.gz'):return set(gzip.decompress(raw).decode('ascii').splitlines())
    if p.suffix=='.txt':return set(raw.decode('ascii').splitlines())
    return {m.decode() for m in re.findall(rb'"geometry"\s*:\s*"([a-f0-9]{64})"',raw)}
def banks():
    H=LAB/'projects/diplom-rl90-history-future/joint-w9';E=LAB/'projects/diplom-rl90-episode-search/paired-parameters'
    C=LAB/'projects/diplom-rl90/composition-hold';G=LAB/'projects/diplom-rl90-mandatory-descent/critical-fuel'
    sources=[H/'excluded.txt',*sorted((H/'banks').glob('*.jsonl')),E/'excluded.txt.gz',*sorted(E.glob('*-maps.jsonl')),C/'block-1.jsonl',C/'block-2.jsonl']
    possible=P/'concurrent-sources.txt'
    if possible.exists():sources+=list(map(Path,possible.read_text().splitlines()))
    audit={};excluded=set()
    for s in sources:
        ids=fingerprints(s);assert ids and all(len(k)==64 for k in ids)
        audit[s.relative_to(LAB).as_posix()]=dict(sha256=sha(s),size=len(ids),added=len(ids-excluded));excluded|=ids
    (P/'excluded.txt').write_text('\n'.join(sorted(excluded))+'\n',encoding='ascii');before=len(excluded)
    sys.path.insert(0,str(DIP));gen=importlib.import_module('results.ARC-dot.source.ARC-stress-100.make_hard_maps')
    dest=P/'banks';dest.mkdir(exist_ok=True);registry={}
    for i in (101,102,111,112,113,114):
        seed=893355000+i;gen.SEED=seed;rr=list(gen.generate(excluded));ids={r['geometry'] for r in rr}
        assert len(rr)==len(ids)==100 and ids.isdisjoint(excluded);excluded|=ids
        for r in rr:r['name']=f'raw-replication-{seed}-'+r['name']
        file=dest/f'{seed}.jsonl';data=b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for r in rr)
        if file.exists():assert file.read_bytes()==data
        else:file.write_bytes(data)
        tiers=Counter(r['tier'] for r in rr);assert sorted(tiers.values())==[25]*4
        registry[str(seed)]=dict(sha256=sha(file),count=len(rr),tiers=tiers)
    write(P/'banks.json',dict(previous=before,new=len(excluded)-before,previous_sha=sha(P/'excluded.txt'),sources=audit,banks=registry,generator=sha(Path(gen.__file__)),freeze=sha(P/'freeze.json')))
    (P/'geometry.txt').write_text('\n'.join(sorted(set.union(*(fingerprints(p) for p in dest.glob('*.jsonl')))))+'\n',encoding='ascii')
    print('banks',before,len(excluded)-before,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('freeze','banks'));m=parser.parse_args().stage
    (lock if m=='freeze' else banks)()
