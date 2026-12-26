import json,shutil
from pathlib import Path
from analysis_support import HERE,checksum
from runtime import ROOT,save
def main():
    staged=HERE/'export';target=ROOT/'results/RL90-2steps/fuelreturn'
    catalog=json.loads((staged/'catalog.json').read_bytes())
    assert checksum(staged/'catalog.json')==checksum(target/'catalog.json')
    for name,entry in catalog['files'].items():
        p=target/name;assert p.stat().st_size==entry['bytes'] and checksum(p)==entry['sha256'],str(p)
    canonical=json.loads((HERE/'canonical-replay.json').read_bytes())
    assert Path(canonical['policy_directory']).resolve()==target.resolve() and canonical['success']
    freeze=json.loads((target/'freeze.json').read_bytes())
    for name,digest in freeze['policy_files'].items():assert checksum(target/name)==digest
    drift={name:[digest,checksum(target.parent/name)] for name,digest in freeze['dependency_files'].items() if checksum(target.parent/name)!=digest}
    assert not {k:v for k,v in drift.items() if k!='survey/search.py'},drift
    save(HERE/'deployment-check.json',dict(catalog_verified=checksum(target/'catalog.json'),files_checked=len(catalog['files']),
        canonical_replay=canonical,earlier_frozen_source_differences=drift))
if __name__=='__main__':
    main()
